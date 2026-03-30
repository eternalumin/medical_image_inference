"""PyTorch ResNet-18 Inference Module for Medical Image Classification"""
import torch
import torch.nn as nn
from torchvision import models
from typing import Dict, Tuple, Optional
import numpy as np
from pathlib import Path


class ResNet18Classifier(nn.Module):
    """ResNet-18 based classifier for medical image classification (PCAM).
    
    Uses pre-trained ResNet-18 from ImageNet, modified for binary classification
    (metastatic vs normal tissue in histopathology images).
    """
    
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super(ResNet18Classifier, self).__init__()
        
        self.model = models.resnet18(pretrained=pretrained)
        
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)
        
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self._device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
    
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run inference and return predictions with probabilities.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Tuple of (predicted_classes, probabilities)
        """
        self.model.eval()
        with torch.no_grad():
            outputs = self.forward(x)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
        return predictions, probabilities
    
    def predict_batch(self, images: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run inference on a batch of images.
        
        Args:
            images: Numpy array of shape (batch_size, H, W, 3)
            
        Returns:
            Tuple of (predictions, probabilities) as numpy arrays
        """
        self.model.eval()
        
        if images.shape[1] != 3:
            images = np.transpose(images, (0, 3, 1, 2))
        
        tensor_images = torch.from_numpy(images).float()
        tensor_images = tensor_images.to(self._device)
        
        with torch.no_grad():
            outputs = self.model(tensor_images)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
            predictions = np.argmax(probabilities, axis=1)
        
        return predictions, probabilities
    
    @property
    def device(self) -> torch.device:
        return self._device
    
    def save(self, path: str):
        """Save model weights to file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
    
    def load(self, path: str):
        """Load model weights from file."""
        self.model.load_state_dict(torch.load(path, map_location=self._device))


def load_pretrained_model(model_path: Optional[str] = None) -> ResNet18Classifier:
    """Load pre-trained ResNet-18 classifier.
    
    Args:
        model_path: Optional path to custom model weights
        
    Returns:
        Loaded ResNet18Classifier model
    """
    model = ResNet18Classifier(num_classes=2, pretrained=True)
    
    if model_path:
        model.load(model_path)
    
    return model


def preprocess_image(image: np.ndarray, target_size: int = 224) -> torch.Tensor:
    """Preprocess a single image for inference.
    
    Args:
        image: Input image as numpy array (H, W, 3)
        target_size: Target size for resizing
        
    Returns:
        Preprocessed tensor ready for model input
    """
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((target_size, target_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return transform(image)


def run_inference(
    model: ResNet18Classifier,
    images: np.ndarray,
    batch_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference on a batch of images.
    
    Args:
        model: ResNet18Classifier instance
        images: Array of images (N, H, W, 3)
        batch_size: Batch size for inference
        
    Returns:
        Tuple of (predictions, probabilities)
    """
    all_predictions = []
    all_probabilities = []
    
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        preds, probs = model.predict_batch(batch)
        all_predictions.extend(preds)
        all_probabilities.extend(probs)
    
    return np.array(all_predictions), np.array(all_probabilities)
