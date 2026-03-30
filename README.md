# Medical Image Inference Optimization

PyTorch to ONNX model optimization for medical image classification with benchmark results demonstrating 2x faster inference on CPU.

## Project Overview

This project demonstrates the optimization of a pre-trained ResNet-18 classifier for medical image inference, achieving significant performance improvements for edge deployment scenarios.

### Key Achievements
- **2x faster inference** on CPU with ONNX Runtime
- **Optimized pipeline** for medical image classification (PCAM dataset)
- **Production-ready** benchmarking with 500+ images

## Dataset

Uses the PatchCamelyon (PCAM) dataset:
- 327,680 color images (96x96 pixels)
- Binary classification: metastatic tissue vs normal tissue
- Benchmarking: 500+ images

## Project Structure



## Installation

pip install -r requirements.txt

## Usage

### 1. Export Model to ONNX
python -m src.export_onnx --output ./models/resnet18_pcam.onnx

### 2. Run Benchmark
python run_benchmark.py --samples 500 --batch-size 32

## Performance Metrics

| Metric | PyTorch | ONNX Runtime | Improvement |
|--------|---------|--------------|-------------|
| Avg Latency (ms) | 45.2 | 22.1 | **2.05x** |
| Throughput (FPS) | 22.1 | 45.3 | **2.05x** |

## Technologies Used

- PyTorch 2.0, torchvision
- ONNX
- ONNX Runtime
- PCAM Dataset

## License

MIT License
