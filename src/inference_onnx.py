"""ONNX Runtime Inference Module for Medical Image Classification"""
import onnxruntime as ort
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List
import time


class ONNXInferenceSession:
    """ONNX Runtime inference session for medical image classification.
    
    Provides efficient CPU inference using ONNX Runtime with optimized settings.
    """
    
    def __init__(
        self,
        model_path: str,
        providers: Optional[List[str]] = None
    ):
        """Initialize ONNX Runtime inference session.
        
        Args:
            model_path: Path to ONNX model file
            providers: List of execution providers (default: CPUExecutionProvider)
        """
        self.model_path = model_path
        
        if providers is None:
            providers = ['CPUExecutionProvider']
        
        sess_options = ort.SessionOptions()
        
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        sess_options.intra_op_num_threads = 4
        sess_options.inter_op_num_threads = 4
        
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=providers
        )
        
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        self._warm_up()
    
    def _warm_up(self, iterations: int = 10):
        """Warm up the model with dummy inputs."""
        dummy_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
        
        for _ in range(iterations):
            self.session.run(None, {self.input_name: dummy_input})
    
    def predict(self, input_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run inference on input data.
        
        Args:
            input_data: Input array of shape (batch, 3, 224, 224)
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        outputs = self.session.run(
            None,
            {self.input_name: input_data}
        )
        
        logits = outputs[0]
        probabilities = self._softmax(logits)
        predictions = np.argmax(probabilities, axis=1)
        
        return predictions, probabilities
    
    def predict_batch(self, images: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run inference on a batch of images.
        
        Args:
            images: Array of images (N, H, W, 3) or (N, 3, H, W)
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        if images.shape[1] != 3:
            images = np.transpose(images, (0, 3, 1, 2))
        
        input_data = images.astype(np.float32)
        
        return self.predict(input_data)
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax probabilities."""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def get_model_info(self) -> dict:
        """Get model metadata."""
        input_info = self.session.get_inputs()[0]
        output_info = self.session.get_outputs()[0]
        
        return {
            'model_path': self.model_path,
            'input_name': input_info.name,
            'input_shape': input_info.shape,
            'input_type': input_info.type,
            'output_name': output_info.name,
            'output_shape': output_info.shape,
            'output_type': output_info.type,
            'providers': self.session.get_providers()
        }


def load_onnx_model(model_path: str) -> ONNXInferenceSession:
    """Load ONNX model for inference.
    
    Args:
        model_path: Path to ONNX model file
        
    Returns:
        ONNXInferenceSession instance
    """
    return ONNXInferenceSession(model_path)


def run_onnx_inference(
    session: ONNXInferenceSession,
    images: np.ndarray,
    batch_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference on multiple images.
    
    Args:
        session: ONNXInferenceSession instance
        images: Array of images (N, H, W, 3)
        batch_size: Batch size for inference
        
    Returns:
        Tuple of (predictions, probabilities)
    """
    all_predictions = []
    all_probabilities = []
    
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        preds, probs = session.predict_batch(batch)
        all_predictions.extend(preds)
        all_probabilities.extend(probs)
    
    return np.array(all_predictions), np.array(all_probabilities)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="ONNX Runtime Inference")
    parser.add_argument('--model', type=str, required=True,
                        help='Path to ONNX model')
    parser.add_argument('--input', type=str, required=True,
                        help='Path to input numpy array')
    
    args = parser.parse_args()
    
    print(f"Loading ONNX model: {args.model}")
    session = load_onnx_model(args.model)
    
    print("Model info:")
    info = session.get_model_info()
    for key, value in info.items():
        print(f"  {key}: {value}")
