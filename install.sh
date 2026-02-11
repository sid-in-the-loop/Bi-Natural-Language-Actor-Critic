#!/bin/bash
# BiNAC Installation Script

set -e

echo "🚀 Installing BiNAC dependencies..."

# 1. Install core requirements
pip install -r requirements.txt

# 2. Install the package in editable mode
pip install -e .

# 3. Special handling for VLLM/Flash-Attn if needed
# (Assuming the user has a CUDA environment ready)
# pip install flash-attn --no-build-isolation

echo "✅ Installation complete. Please ensure your CUDA drivers and NCCL are correctly configured."
echo "💡 To download datasets, run: python scripts/prepare_data.py"
