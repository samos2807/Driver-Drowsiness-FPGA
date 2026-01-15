#!/bin/bash
#
# Compilation Script for MobileNetV2 on KR260 DPU
# Converts quantized xmodel to optimized format for DPU B4096
#

echo "======================================================================"
echo "MobileNetV2 Compilation for Xilinx KR260 DPU"
echo "======================================================================"

# ============================================================
# Configuration
# ============================================================
XMODEL_INPUT="quantized_model/MobileNetV2Drowsy_int.xmodel"
ARCH_JSON="/opt/vitis_ai/compiler/arch/DPUCZDX8G/KR260/arch.json"
OUTPUT_DIR="compiled_model"
OUTPUT_NAME="mobilenet_final"

# Create output directory
mkdir -p $OUTPUT_DIR

# ============================================================
# Check files exist
# ============================================================
echo ""
echo "[1/3] Checking input files..."

if [ ! -f "$XMODEL_INPUT" ]; then
    echo "ERROR: Quantized xmodel not found: $XMODEL_INPUT"
    echo "Please run quantization first!"
    exit 1
fi

if [ ! -f "$ARCH_JSON" ]; then
    echo "ERROR: Architecture file not found: $ARCH_JSON"
    echo "Please check Vitis AI installation!"
    exit 1
fi

echo "✓ Input xmodel found: $XMODEL_INPUT"
echo "✓ Architecture file found: $ARCH_JSON"

# ============================================================
# Run Vitis AI Compiler
# ============================================================
echo ""
echo "[2/3] Running Vitis AI compiler..."
echo "Target: KR260 DPU (DPUCZDX8G_ISA1_B4096)"
echo ""

vai_c_xir \
    --xmodel $XMODEL_INPUT \
    --arch $ARCH_JSON \
    --output_dir $OUTPUT_DIR \
    --net_name $OUTPUT_NAME

# Check compilation result
if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Compilation successful!"
else
    echo ""
    echo "✗ Compilation failed!"
    exit 1
fi

# ============================================================
# Verify output
# ============================================================
echo ""
echo "[3/3] Verifying output..."

COMPILED_XMODEL="$OUTPUT_DIR/${OUTPUT_NAME}.xmodel"

if [ -f "$COMPILED_XMODEL" ]; then
    echo "✓ Compiled xmodel generated: $COMPILED_XMODEL"
    
    # Get file size
    SIZE=$(ls -lh $COMPILED_XMODEL | awk '{print $5}')
    echo "  File size: $SIZE"
else
    echo "✗ Compiled xmodel not found!"
    exit 1
fi

# ============================================================
# Summary
# ============================================================
echo ""
echo "======================================================================"
echo "COMPILATION COMPLETE"
echo "======================================================================"
echo "Input:  $XMODEL_INPUT"
echo "Output: $COMPILED_XMODEL"
echo "Arch:   DPUCZDX8G_ISA1_B4096 (KR260)"
echo ""
echo "Next steps:"
echo "1. Copy $COMPILED_XMODEL to KR260"
echo "2. Place in /home/petalinux/drowsy_detection/"
echo "3. Update XMODEL_PATH in your Python script"
echo "======================================================================"

# ============================================================
# Additional Info
# ============================================================
echo ""
echo "Compilation details:"
vai_c_xir --version
echo ""
echo "To copy to KR260:"
echo "  scp $COMPILED_XMODEL petalinux@<KR260_IP>:/home/petalinux/drowsy_detection/"
echo ""
echo "Done!"
