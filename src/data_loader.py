"""PCAM Dataset Loader for Medical Image Inference"""
import os
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
try:
    import tensorflow_datasets as tfds
    TFDS_AVAILABLE = True
except ImportError:
    TFDS_AVAILABLE = False


class PCAMDataset(Dataset):
    """PCAM (PatchCamelyon) Dataset loader for medical image classification.
    
    The PCAM dataset contains 327,680 color images (96x96 pixels) extracted from
    histopathology scans. Binary classification: metastatic tissue vs normal tissue.
    """
    
    def __init__(
        self,
        data_dir: str = "./data",
        split: str = "test",
        transform: Optional[transforms.Compose] = None,
        max_samples: Optional[int] = None
    ):
        self.data_dir = data_dir
        self.split = split
        self.transform = transform
        self.max_samples = max_samples
        self.images = []
        self.labels = []
        
        self._load_data()
    
    def _load_data(self):
        """Load PCAM dataset using tensorflow_datasets or from numpy files."""
        data_path = Path(self.data_dir)
        
        if TFDS_AVAILABLE:
            try:
                dataset, info = tfds.load(
                    'patchcamelyon',
                    split=self.split,
                    with_info=True,
                    data_dir=str(data_path / 'tfds')
                )
                
                for i, sample in enumerate(tfds.as_numpy(dataset)):
                    if self.max_samples and i >= self.max_samples:
                        break
                    self.images.append(sample['image'])
                    self.labels.append(sample['label'])
            except Exception as e:
                print(f"Could not load from TFDS: {e}")
                self._load_from_numpy(data_path)
        else:
            self._load_from_numpy(data_path)
    
    def _load_from_numpy(self, data_path: Path):
        """Load data from numpy files if TFDS is not available."""
        images_path = data_path / f"pcam_{self.split}_images.npy"
        labels_path = data_path / f"pcam_{self.split}_labels.npy"
        
        if images_path.exists() and labels_path.exists():
            self.images = np.load(images_path)
            self.labels = np.load(labels_path)
        else:
            print(f"Warning: Could not find dataset files at {data_path}")
            print("Using synthetic data for demonstration...")
            self._generate_synthetic_data()
    
    def _generate_synthetic_data(self):
        """Generate synthetic medical images for testing when dataset unavailable."""
        num_samples = self.max_samples if self.max_samples else 500
        
        np.random.seed(42)
        self.images = np.random.randint(
            0, 255, 
            size=(num_samples, 96, 96, 3), 
            dtype=np.uint8
        )
        self.labels = np.random.randint(0, 2, size=(num_samples,))
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = self.images[idx]
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_pcam_dataloader(
    batch_size: int = 32,
    num_samples: int = 500,
    data_dir: str = "./data",
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """Create train and test dataloaders for PCAM dataset.
    
    Args:
        batch_size: Number of images per batch
        num_samples: Number of samples to use for benchmarking
        data_dir: Directory to store/load dataset
        num_workers: Number of worker processes for data loading
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    test_dataset = PCAMDataset(
        data_dir=data_dir,
        split="test",
        transform=transform,
        max_samples=num_samples
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    train_dataset = PCAMDataset(
        data_dir=data_dir,
        split="train",
        transform=transform,
        max_samples=num_samples
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


def get_sample_images(num_samples: int = 500) -> Tuple[np.ndarray, np.ndarray]:
    """Get sample images and labels for benchmarking.
    
    Args:
        num_samples: Number of sample images to return
        
    Returns:
        Tuple of (images, labels) as numpy arrays
    """
    dataset = PCAMDataset(max_samples=num_samples)
    return np.array(dataset.images), np.array(dataset.labels)
