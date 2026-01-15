#!/usr/bin/env python3
"""
Quantization Script for MobileNetV2 Drowsiness Detection
Converts FP32 model to INT8 for DPU deployment
"""

import os
import sys
import torch
import torchvision.transforms as transforms
from torchvision import datasets
from torch.utils.data import DataLoader
from pytorch_nndct.apis import torch_quantizer

# ============================================================
# Configuration
# ============================================================
MODEL_PATH = "mobilenet_drowsy_best.pth"  # Your trained PyTorch model
CALIB_DIR = "calibration_data"  # Directory with calibration images
BATCH_SIZE = 32
NUM_CALIB_IMAGES = 1000  # Number of images for calibration
DEVICE = "cpu"  # Quantization runs on CPU

OUTPUT_DIR = "quantized_model"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Model Definition
# ============================================================
import torchvision.models as models

class MobileNetV2Drowsy(torch.nn.Module):
    def __init__(self, num_classes=2):
        super(MobileNetV2Drowsy, self).__init__()
        self.model = models.mobilenet_v2(pretrained=False)
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = torch.nn.Linear(in_features, num_classes)
    
    def forward(self, x):
        return self.model(x)

# ============================================================
# Data Preparation
# ============================================================

def get_calibration_loader():
    """
    Create DataLoader for calibration data
    CRITICAL: Use same preprocessing as training!
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225]     # ImageNet std
        )
    ])
    
    calib_dataset = datasets.ImageFolder(CALIB_DIR, transform=transform)
    
    # Limit to NUM_CALIB_IMAGES
    if len(calib_dataset) > NUM_CALIB_IMAGES:
        indices = list(range(NUM_CALIB_IMAGES))
        calib_dataset = torch.utils.data.Subset(calib_dataset, indices)
    
    calib_loader = DataLoader(
        calib_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4
    )
    
    return calib_loader

# ============================================================
# Quantization
# ============================================================

def quantize_model():
    print("="*70)
    print("MobileNetV2 Quantization for Xilinx DPU")
    print("="*70)
    
    # Load trained model
    print(f"\n[1/5] Loading model from {MODEL_PATH}...")
    model = MobileNetV2Drowsy(num_classes=2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print("✓ Model loaded")
    
    # Get calibration data
    print(f"\n[2/5] Loading calibration data from {CALIB_DIR}...")
    calib_loader = get_calibration_loader()
    print(f"✓ Loaded {len(calib_loader.dataset)} images")
    
    # Create quantizer
    print("\n[3/5] Creating quantizer...")
    input_shape = (1, 3, 224, 224)
    dummy_input = torch.randn(input_shape)
    
    quantizer = torch_quantizer(
        quant_mode='calib',  # First run: calibration mode
        module=model,
        input_args=dummy_input,
        output_dir=OUTPUT_DIR
    )
    
    quant_model = quantizer.quant_model
    print("✓ Quantizer created")
    
    # Run calibration
    print(f"\n[4/5] Running calibration on {len(calib_loader)} batches...")
    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(calib_loader):
            images = images.to(DEVICE)
            _ = quant_model(images)
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {batch_idx + 1}/{len(calib_loader)} batches")
    
    # Export calibration results
    quantizer.export_quant_config()
    print("✓ Calibration complete")
    
    # Test quantization
    print("\n[5/5] Testing quantized model...")
    quantizer = torch_quantizer(
        quant_mode='test',  # Second run: test mode
        module=model,
        input_args=dummy_input,
        output_dir=OUTPUT_DIR
    )
    
    quant_model = quantizer.quant_model
    
    # Run test batches
    test_batches = min(5, len(calib_loader))
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(calib_loader):
            if batch_idx >= test_batches:
                break
            
            images = images.to(DEVICE)
            outputs = quant_model(images)
            _, predicted = torch.max(outputs, 1)
            
            accuracy = (predicted == labels).float().mean().item()
            print(f"  Test batch {batch_idx + 1}: Accuracy = {accuracy*100:.2f}%")
    
    # Export quantized model
    quantizer.export_xmodel(deploy_check=False)
    print("✓ Quantized model exported")
    
    print("\n" + "="*70)
    print("QUANTIZATION COMPLETE")
    print("="*70)
    print(f"Output directory: {OUTPUT_DIR}")
    print("Files generated:")
    print("  - MobileNetV2Drowsy_int.xmodel (quantized model)")
    print("  - quant_info.json (quantization parameters)")
    print("\nNext step: Compile for KR260 DPU")
    print("="*70)

if __name__ == "__main__":
    quantize_model()
