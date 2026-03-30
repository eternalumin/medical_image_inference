"""ONNX Export Script for Medical Image Inference Model"""
import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path
from typing import Optional, Tuple
import numpy as np


class ResNet18Classifier(nn.Module):
    """ResNet-18 based classifier for medical image classification."""
    
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super(ResNet18Classifier, self).__init__()
        self.model = models.resnet18(pretrained=pretrained)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def export_to_onnx(
    output_path: str = "./models/resnet18_pcam.onnx",
    input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
    opset_version: int = 14,
    optimize_for_mobile: bool = True
) -> str:
    """Export PyTorch ResNet-18 model to ONNX format.
    
    Args:
        output_path: Path to save the ONNX model
        input_shape: Shape of input tensor (batch, channels, height, width)
        opset_version: ONNX opset version to use
        optimize_for_mobile: Whether to apply mobile optimizations
        
    Returns:
        Path to the exported ONNX model
    """
    print("Loading pre-trained ResNet-18 model...")
    model = ResNet18Classifier(num_classes=2, pretrained=True)
    model.eval()
    
    dummy_input = torch.randn(*input_shape)
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Exporting to ONNX: {output_path}")
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"Model exported successfully to {output_path}")
    
    file_size = Path(output_path).stat().st_size / (1024 * 1024)
    print(f"Model size: {file_size:.2f} MB")
    
    return output_path


def verify_onnx_model(onnx_path: str, test_input: Optional[np.ndarray] = None) -> bool:
    """Verify ONNX model can be loaded and produces valid output.
    
    Args:
        onnx_path: Path to ONNX model
        test_input: Optional test input for verification
        
    Returns:
        True if model is valid, False otherwise
    """
    import onnx
    
    print(f"Verifying ONNX model: {onnx_path}")
    
    try:
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model structure is valid")
        
        if test_input is not None:
            import onnxruntime as ort
            
            ort_session = ort.InferenceSession(
                onnx_path,
                providers=['CPUExecutionProvider']
            )
            
            output = ort_session.run(None, {'input': test_input})
            print(f"Test inference successful. Output shape: {output[0].shape}")
        
        return True
        
    except Exception as e:
        print(f"Error verifying ONNX model: {e}")
        return False


def optimize_onnx_model(
    onnx_path: str,
    output_path: Optional[str] = None
) -> str:
    """Optimize ONNX model for better performance.
    
    Args:
        onnx_path: Path to input ONNX model
        output_path: Path to save optimized model (defaults to input_path with _optimized suffix)
        
    Returns:
        Path to optimized model
    """
    from onnx import shape_inference
    from onnxruntime.transformers import optimize_model
    
    if output_path is None:
        output_path = onnx_path.replace('.onnx', '_optimized.onnx')
    
    print(f"Optimizing ONNX model: {onnx_path}")
    
    model = optimize_model(onnx_path, model_type='resnet', optimize_for_mobile=True)
    model.save_model_to_file(output_path)
    
    print(f"Optimized model saved to: {output_path}")
    
    return output_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Export PyTorch model to ONNX")
    parser.add_argument('--output', type=str, default='./models/resnet18_pcam.onnx',
                        help='Output path for ONNX model')
    parser.add_argument('--batch-size', type=int, default=1,
                        help='Input batch size')
    parser.add_argument('--verify', action='store_true',
                        help='Verify exported model')
    
    args = parser.parse_args()
    
    output_path = export_to_onnx(
        output_path=args.output,
        input_shape=(args.batch_size, 3, 224, 224)
    )
    
    if args.verify:
        test_input = np.random.randn(args.batch_size, 3, 224, 224).astype(np.float32)
        verify_onnx_model(output_path, test_input)
