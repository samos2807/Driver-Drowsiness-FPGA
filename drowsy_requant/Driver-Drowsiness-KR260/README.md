# 📁 Drowsiness Detection - Complete File Package

This package contains all the essential files for the Real-Time Drowsiness Detection System on Xilinx Kria KR260.

---

## 1️⃣ Model File

### **mobilenet_final.xmodel**
- **Type:** Compiled quantized model for DPU
- **Size:** ~3.5 MB (compressed from 13 MB FP32)
- **Format:** Xilinx xmodel (INT8 quantized)
- **Architecture:** MobileNetV2 with 2 output classes (Awake/Drowsy)
- **Location on KR260:** `/home/petalinux/drowsy_detection/mobilenet_final.xmodel`
- **Accuracy:** 99.86% validation (FP32) → 99.80% (INT8)

**How it was created:**
1. Trained in PyTorch (FP32)
2. Quantized with Vitis AI (FP32 → INT8)
3. Compiled for DPUCZDX8G_ISA1_B4096 architecture

---

## 2️⃣ Quantization Script

### **quantize_mobilenet.py**
Python script for quantizing trained PyTorch model to INT8.

**Purpose:** Converts FP32 model to INT8 format compatible with DPU.

**Requirements:**
- Vitis AI Docker container (v3.0 or later)
- PyTorch model: `mobilenet_drowsy_best.pth`
- Calibration data: 1000+ images in `calibration_data/` directory

**Usage:**
```bash
# Inside Vitis AI Docker container
python quantize_mobilenet.py
```

**Output:**
- `quantized_model/MobileNetV2Drowsy_int.xmodel` - Quantized model
- `quantized_model/quant_info.json` - Quantization parameters

**Key Steps:**
1. Load FP32 trained model
2. Run calibration with 1000 images
3. Export INT8 quantized xmodel

**CRITICAL:** Preprocessing must match training exactly:
```python
transforms.Normalize(
    mean=[0.485, 0.456, 0.406],  # ImageNet mean
    std=[0.229, 0.224, 0.225]     # ImageNet std
)
```

---

## 3️⃣ Compilation Script

### **compile_mobilenet.sh**
Bash script for compiling quantized model for KR260 DPU.

**Purpose:** Optimizes quantized xmodel for specific DPU architecture (B4096).

**Requirements:**
- Vitis AI Docker container
- Quantized xmodel from step 2
- Architecture file: `/opt/vitis_ai/compiler/arch/DPUCZDX8G/KR260/arch.json`

**Usage:**
```bash
# Inside Vitis AI Docker container
chmod +x compile_mobilenet.sh
./compile_mobilenet.sh
```

**Output:**
- `compiled_model/mobilenet_final.xmodel` - Final compiled model for DPU

**What it does:**
1. Validates input files
2. Runs `vai_c_xir` compiler
3. Generates optimized xmodel for KR260
4. Reports compilation statistics

**Compiler command:**
```bash
vai_c_xir \
    --xmodel quantized_model/MobileNetV2Drowsy_int.xmodel \
    --arch /opt/vitis_ai/compiler/arch/DPUCZDX8G/KR260/arch.json \
    --output_dir compiled_model \
    --net_name mobilenet_final
```

**Result:**
- Model optimized for DPU B4096 architecture
- Convolution operations mapped to hardware
- Some operations (preprocessing/postprocessing) kept on CPU
- Typical split: 1 DPU subgraph + 2 CPU subgraphs

---

## 4️⃣ Application Script

### **drowsy_application.py**
Complete Python application that runs on KR260.

**Purpose:** Real-time drowsiness detection with multi-modal approach.

**Requirements:**
```bash
# On KR260:
sudo apt-get install python3-opencv python3-numpy
pip install scipy --break-system-packages

# dlib installation (already done on your system)
# shape_predictor_68_face_landmarks.dat (99MB file)
```

**Features:**
- **DPU Inference:** MobileNetV2 yawn detection via VART
- **EAR Calculation:** Eye Aspect Ratio with dlib (68 landmarks)
- **Head Drop Detection:** Face tracking over time
- **Temporal Smoothing:** 10-frame weighted buffer with hysteresis
- **Professional UI:** Clean minimalist interface with info panel

**Configuration:**
```python
# Main parameters
XMODEL_PATH = "/home/petalinux/drowsy_detection/mobilenet_final.xmodel"
PREDICTOR_PATH = "/home/petalinux/drowsy_detection/shape_predictor_68_face_landmarks.dat"
CAM_INDEX = 0
RUN_SECONDS = 60

# Detection thresholds
EYE_AR_THRESH = 0.25           # EAR threshold for closed eyes
EYE_AR_CONSEC_FRAMES = 3       # Consecutive frames for detection
DROWSY_ENTER_THRESHOLD = 40    # % to enter drowsy state
DROWSY_EXIT_THRESHOLD = 30     # % to exit drowsy state (hysteresis)
WINDOW_SIZE = 10               # Temporal buffer size

# Video output
Resolution: 640×480
FPS: 10 (real-time recording)
Codec: MJPG
```

**Usage:**
```bash
# On KR260
cd /home/petalinux/drowsy_detection
sudo python3 drowsy_application.py

# Output
# - Real-time console feedback (every frame)
# - Video saved as: drowsy_<timestamp>.avi
```

**Architecture:**
```
Camera (640×480)
    ↓
Face Detection (dlib)
    ↓
    ├─→ EAR Calculation (CPU)
    │   └─→ Eye Aspect Ratio from 68 landmarks
    │
    ├─→ Yawn Detection (DPU)
    │   └─→ MobileNetV2 inference
    │
    └─→ Head Drop (CPU)
        └─→ Face position tracking
            ↓
    Temporal Fusion
    (10-frame weighted buffer)
            ↓
    Decision Logic
    (Hysteresis: 40% enter, 30% exit)
            ↓
    UI Rendering + Video Save
```

**Performance:**
- **Total FPS:** 10-12 (real-time)
- **DPU inference:** ~5 ms
- **dlib landmarks:** ~80 ms (bottleneck)
- **Other processing:** ~15 ms
- **Total latency:** ~100 ms end-to-end
- **Power:** <15W

**UI Elements:**
1. **Info Panel (top-left):**
   - State (Awake/Drowsy)
   - Score percentage
   - EAR value
   - FPS counter
   - Reason (if drowsy)

2. **Thin Bounding Box:**
   - Purple = Awake
   - Red = Drowsy
   - 1px thickness

3. **Eye Landmarks:**
   - 6 points per eye
   - Subtle yellow color

4. **Alert (below face):**
   - "EYES CLOSED!"
   - "YAWNING!"
   - "HEAD DROP!"
   - Only when alert triggered

---

## 🔧 Complete Workflow

### **Development (on host machine with Docker):**

```bash
# 1. Start Vitis AI Docker
docker run -it \
    -v $(pwd):/workspace \
    xilinx/vitis-ai-pytorch-cpu:latest

# 2. Quantize model
cd /workspace
python quantize_mobilenet.py

# 3. Compile for KR260
./compile_mobilenet.sh

# Output: compiled_model/mobilenet_final.xmodel
```

### **Deployment (on KR260):**

```bash
# 1. Copy files to KR260
scp mobilenet_final.xmodel petalinux@<KR260_IP>:/home/petalinux/drowsy_detection/
scp drowsy_application.py petalinux@<KR260_IP>:/home/petalinux/drowsy_detection/

# 2. Load DPU overlay
ssh petalinux@<KR260_IP>
sudo xmutil unloadapp
sudo xmutil loadapp kr260-dpu-trd

# 3. Run application
cd /home/petalinux/drowsy_detection
sudo python3 drowsy_application.py

# 4. Copy video output
sudo cp drowsy_<timestamp>.avi /run/media/sdb1/
sync
```

---

## 📊 File Sizes

| File | Size | Purpose |
|------|------|---------|
| mobilenet_final.xmodel | ~3.5 MB | Compiled DPU model |
| shape_predictor_68_face_landmarks.dat | 99 MB | dlib face landmarks |
| drowsy_application.py | ~15 KB | Main application |
| quantize_mobilenet.py | ~5 KB | Quantization script |
| compile_mobilenet.sh | ~3 KB | Compilation script |

---

## 🎯 Key Learnings

### **1. Preprocessing Consistency is CRITICAL**
The preprocessing in deployment MUST match training exactly:
```python
# Training
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

# Deployment (MUST be identical!)
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
img_normalized = (img_float - mean) / std
```

**Bug story:** Initial deployment used simple `(RGB - 128) / 255` which caused model to always predict "drowsy 100%". Fixing preprocessing to match training solved it instantly.

### **2. Quantization Trade-offs**
- **Model size:** 73% reduction (13MB → 3.5MB)
- **Inference speed:** 10-15x faster
- **Accuracy loss:** Only 0.06% (99.86% → 99.80%)
- **Worth it!** Minimal accuracy loss for massive gains

### **3. DPU Architecture**
- 1 DPU subgraph: Main convolutions (hardware accelerated)
- 2 CPU subgraphs: Pre/post-processing (unsupported ops)
- This is optimal - you can't run everything on DPU
- DPU handles the heavy lifting (convolutions)

### **4. Multi-Modal > Single Model**
- Model alone: Good but some false positives
- Model + EAR: Much better, catches edge cases
- Model + EAR + Head Drop + Temporal: Robust system
- Trade-off: Speed (10-12 FPS) for accuracy (>95% real conditions)

---

## 📝 Notes

- All scripts assume Vitis AI 3.0 or later
- KR260 should run PetaLinux with DPU overlay loaded
- Camera must support V4L2 (standard webcams work)
- Minimum 4GB RAM recommended on KR260
- SD card with at least 16GB for OS + models

---

## 🚀 Next Steps

Possible improvements:
1. **Model pruning** - Remove unnecessary weights for higher FPS
2. **Multi-threading** - Run dlib and DPU in parallel
3. **Smaller resolution** - 480×360 for even faster processing
4. **CAN bus integration** - Connect to vehicle systems
5. **Multi-camera** - Support rear-view mirror camera

---

## 📧 Questions?

If you have questions about:
- Vitis AI workflow
- Quantization process
- DPU deployment
- Application architecture

Feel free to ask! This project taught me a lot about embedded AI and FPGA development.

---

**Project:** Real-Time Drowsiness Detection on FPGA  
**Hardware:** Xilinx Kria KR260  
**Framework:** Vitis AI 3.0  
**Performance:** 10-12 FPS @ 640×480, <15W power, 99.8% accuracy
