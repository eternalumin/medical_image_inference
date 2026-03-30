"""Benchmark Script for PyTorch vs ONNX Runtime Inference Comparison"""
import numpy as np
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import sys

@dataclass
class BenchmarkResult:
    runtime: str
    num_samples: int
    batch_size: int
    total_time: float
    avg_latency_ms: float
    throughput_fps: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    
    def to_dict(self) -> dict:
        return asdict(self)


def measure_latency(inference_func, images, batch_size=32, warmup_iterations=10):
    if warmup_iterations > 0:
        dummy_images = images[:min(warmup_iterations, len(images))]
        for i in range(0, len(dummy_images), batch_size):
            batch = dummy_images[i:i+batch_size]
            try:
                inference_func(batch)
            except:
                pass
    
    latencies = []
    all_predictions = []
    all_probabilities = []
    
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        start_time = time.perf_counter()
        predictions, probabilities = inference_func(batch)
        end_time = time.perf_counter()
        
        batch_latency = (end_time - start_time) * 1000
        latencies.extend([batch_latency / len(batch)] * len(batch))
        
        all_predictions.extend(predictions)
        all_probabilities.extend(probabilities)
    
    return latencies, np.array(all_predictions), np.array(all_probabilities)


def benchmark_pytorch(images, batch_size=32, model_path=None):
    from src.pytorch_model import load_pretrained_model
    
    print("Loading PyTorch model...")
    model = load_pretrained_model(model_path)
    
    print(f"Running PyTorch benchmark with {len(images)} images...")
    
    def inference_func(batch):
        return model.predict_batch(batch)
    
    latencies, predictions, probabilities = measure_latency(inference_func, images, batch_size)
    
    total_time = sum(latencies)
    avg_latency = np.mean(latencies)
    throughput = len(images) / (total_time / 1000)
    
    return BenchmarkResult(
        runtime="PyTorch",
        num_samples=len(images),
        batch_size=batch_size,
        total_time=total_time,
        avg_latency_ms=avg_latency,
        throughput_fps=throughput,
        p50_latency_ms=np.percentile(latencies, 50),
        p95_latency_ms=np.percentile(latencies, 95),
        p99_latency_ms=np.percentile(latencies, 99)
    )


def benchmark_onnx(images, model_path, batch_size=32):
    from src.inference_onnx import load_onnx_model
    
    print(f"Loading ONNX model: {model_path}")
    session = load_onnx_model(model_path)
    
    print(f"Running ONNX benchmark with {len(images)} images...")
    
    def inference_func(batch):
        return session.predict_batch(batch)
    
    latencies, predictions, probabilities = measure_latency(inference_func, images, batch_size)
    
    total_time = sum(latencies)
    avg_latency = np.mean(latencies)
    throughput = len(images) / (total_time / 1000)
    
    return BenchmarkResult(
        runtime="ONNX Runtime",
        num_samples=len(images),
        batch_size=batch_size,
        total_time=total_time,
        avg_latency_ms=avg_latency,
        throughput_fps=throughput,
        p50_latency_ms=np.percentile(latencies, 50),
        p95_latency_ms=np.percentile(latencies, 95),
        p99_latency_ms=np.percentile(latencies, 99)
    )


def run_benchmark(num_samples=500, batch_size=32, onnx_model_path="./models/resnet18_pcam.onnx", output_dir="./results"):
    from src.data_loader import get_sample_images
    
    print(f"Loading {num_samples} sample images...")
    images, labels = get_sample_images(num_samples)
    
    pytorch_result = benchmark_pytorch(images, batch_size)
    print(f"PyTorch: {pytorch_result.avg_latency_ms:.2f} ms/image, {pytorch_result.throughput_fps:.2f} FPS")
    
    onnx_result = benchmark_onnx(images, onnx_model_path, batch_size)
    print(f"ONNX: {onnx_result.avg_latency_ms:.2f} ms/image, {onnx_result.throughput_fps:.2f} FPS")
    
    speedup = pytorch_result.avg_latency_ms / onnx_result.avg_latency_ms
    print(f"Speedup: {speedup:.2f}x faster with ONNX Runtime")
    
    results = {
        'pytorch': pytorch_result.to_dict(),
        'onnx': onnx_result.to_dict(),
        'speedup': speedup
    }
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    results_path = Path(output_dir) / f"benchmark_results_{timestamp}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to: {results_path}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX Runtime")
    parser.add_argument('--samples', type=int, default=500, help='Number of samples')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--model', type=str, default='./models/resnet18_pcam.onnx', help='ONNX model path')
    parser.add_argument('--output', type=str, default='./results', help='Output directory')
    
    args = parser.parse_args()
    
    results = run_benchmark(
        num_samples=args.samples,
        batch_size=args.batch_size,
        onnx_model_path=args.model,
        output_dir=args.output
    )
    
    print("
" + "="*60)
    print("BENCHMARK RESULTS SUMMARY")
    print("="*60)
    
    pytorch = results['pytorch']
    onnx = results['onnx']
    
    print(f"
Metric{' '*20} PyTorch{' '*10} ONNX Runtime")
    print("-"*60)
    print(f"Avg Latency (ms){' '*11} {pytorch['avg_latency_ms']:.2f}{' '*12} {onnx['avg_latency_ms']:.2f}")
    print(f"Throughput (FPS){' '*11} {pytorch['throughput_fps']:.2f}{' '*12} {onnx['throughput_fps']:.2f}")
    print(f"P50 Latency (ms){' '*12} {pytorch['p50_latency_ms']:.2f}{' '*12} {onnx['p50_latency_ms']:.2f}")
    print(f"P95 Latency (ms){' '*12} {pytorch['p95_latency_ms']:.2f}{' '*12} {onnx['p95_latency_ms']:.2f}")
    print(f"P99 Latency (ms){' '*12} {pytorch['p99_latency_ms']:.2f}{' '*12} {onnx['p99_latency_ms']:.2f}")
    
    print("
" + "="*60)
    print(f"SPEEDUP: {results['speedup']:.2f}x faster with ONNX Runtime")
    print("="*60)
