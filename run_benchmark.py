#!/usr/bin/env python
"""One-command benchmark runner for Medical Image Inference Optimization."""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.benchmark import run_benchmark, print_benchmark_summary

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Medical Image Inference Benchmark")
    parser.add_argument('--samples', type=int, default=500,
                        help='Number of samples to benchmark')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for inference')
    parser.add_argument('--model', type=str, 
                        default='./models/resnet18_pcam.onnx',
                        help='Path to ONNX model')
    parser.add_argument('--output', type=str, default='./results',
                        help='Output directory for results')
    
    args = parser.parse_args()
    
    print("="*60)
    print("Medical Image Inference Benchmark")
    print("PyTorch vs ONNX Runtime Comparison")
    print("="*60)
    print()
    
    results = run_benchmark(
        num_samples=args.samples,
        batch_size=args.batch_size,
        onnx_model_path=args.model,
        output_dir=args.output
    )
    
    print_benchmark_summary(results)
