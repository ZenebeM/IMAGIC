"""
Dataset classes for multimodal GI cancer data
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
from PIL import Image
import json


class MultimodalGIDataset(Dataset):
    """
    Dataset for multimodal gastrointestinal cancer images
    Supports endoscopy, CT, and histopathology modalities
    """
    
    def __init__(
        self,
        data_root: Path,
        split: str = "train",
        transform: Optional[Any] = None,
        modalities: Tuple[str, ...] = ("endoscopy", "ct", "histopathology"),
        class_mapping: Optional[Dict[str, int]] = None,
        metadata_file: Optional[Path] = None
    ):
        """
        Initialize multimodal dataset
        
        Args:
            data_root: Root directory containing data
            split: Dataset split ('train', 'val', 'test')
            transform: Transformations to apply
            modalities: List of modalities to include
            class_mapping: Mapping from class names to indices
            metadata_file: CSV file containing metadata
        """
        self.data_root = Path(data_root)
        self.split = split
        self.transform = transform
        self.modalities = modalities
        
        # Default class mapping for GI cancers
        if class_mapping is None:
            self.class_mapping = {
                "colorectal": 0,
                "esophageal": 1,
                "gastric": 2,
                "liver": 3,
                "pancreatic": 4
            }
        else:
            self.class_mapping = class_mapping
        
        # Load metadata
        self.metadata = self._load_metadata(metadata_file)
        self.samples = self._prepare_samples()
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
    
    def _load_metadata(self, metadata_file: Optional[Path]) -> pd.DataFrame:
        """Load dataset metadata"""
        if metadata_file is None:
            # Create synthetic metadata for demonstration
            metadata = pd.DataFrame({
                'sample_id': [],
                'class': [],
                'split': [],
                'endoscopy_path': [],
                'ct_path': [],
                'histopathology_path': []
            })
        else:
            metadata = pd.read_csv(metadata_file)
        
        return metadata
    
    def _prepare_samples(self) -> List[Dict]:
        """Prepare samples based on metadata"""
        samples = []
        
        if not self.metadata.empty:
            # Filter by split
            split_metadata = self.metadata[self.metadata['split'] == self.split]
            
            for _, row in split_metadata.iterrows():
                sample = {
                    'sample_id': row['sample_id'],
                    'class': self.class_mapping[row['class']],
                    'paths': {}
                }
                
                # Add paths for each modality
                for modality in self.modalities:
                    path_key = f"{modality}_path"
                    if path_key in row:
                        sample['paths'][modality] = self.data_root / row[path_key]
                
                samples.append(sample)
        else:
            # Fallback: look for data in directory structure
            for class_name, class_idx in self.class_mapping.items():
                class_dir = self.data_root / self.split / class_name
                if class_dir.exists():
                    # Find matching samples across modalities
                    # This assumes consistent naming across modalities
                    # Implementation depends on your specific data structure
                    pass
        
        return samples
    
    def _load_image(self, path: Path) -> torch.Tensor:
        """Load and preprocess image"""
        try:
            img = Image.open(path).convert('RGB')
            if self.transform:
                img = self.transform(img)
            return img
        except Exception as e:
            print(f"Error loading image {path}: {e}")
            # Return zero tensor as fallback
            return torch.zeros((3, 224, 224))
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        """Get multimodal sample"""
        sample = self.samples[idx]
        
        # Load images for each modality
        images = []
        for modality in self.modalities:
            if modality in sample['paths']:
                img = self._load_image(sample['paths'][modality])
            else:
                # Return zero tensor for missing modality
                img = torch.zeros((3, 224, 224))
            images.append(img)
        
        # Stack images (endo, ct, histo)
        label = sample['class']
        sample_id = sample['sample_id']
        
        return (*images, label, sample_id)


class ModalityDropoutDataset(Dataset):
    """
    Dataset wrapper that applies modality dropout during training
    for robustness to missing modalities
    """
    
    def __init__(
        self,
        dataset: Dataset,
        dropout_rate: float = 0.2,
        mode: str = "random"
    ):
        self.dataset = dataset
        self.dropout_rate = dropout_rate
        self.mode = mode
        
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        """Apply modality dropout to sample"""
        sample = self.dataset[idx]
        
        # Unpack: images + label + sample_id
        *images, label, sample_id = sample
        
        # Apply modality dropout during training
        if self.dataset.training and self.dropout_rate > 0:
            if self.mode == "random":
                # Randomly drop modalities
                for i in range(len(images)):
                    if np.random.random() < self.dropout_rate:
                        images[i] = torch.zeros_like(images[i])
            elif self.mode == "scheduled":
                # More sophisticated dropout strategy
                pass
        
        return (*images, label, sample_id)


def create_data_loaders(
    data_root: Path,
    batch_size: int = 16,
    num_workers: int = 4,
    transforms: Optional[Dict[str, Any]] = None,
    modality_dropout: bool = False,
    **kwargs
) -> Dict[str, DataLoader]:
    """
    Create data loaders for train, validation, and test sets
    
    Returns:
        Dictionary with 'train', 'val', 'test' DataLoader instances
    """
    from .transforms import get_transforms
    
    if transforms is None:
        transforms = get_transforms()
    
    # Create datasets
    datasets = {}
    for split in ['train', 'val', 'test']:
        dataset = MultimodalGIDataset(
            data_root=data_root,
            split=split,
            transform=transforms[split],
            **kwargs
        )
        
        # Apply modality dropout for training
        if split == 'train' and modality_dropout:
            dataset = ModalityDropoutDataset(
                dataset=dataset,
                dropout_rate=0.2
            )
        
        datasets[split] = dataset
    
    # Create data loaders
    dataloaders = {}
    for split, dataset in datasets.items():
        shuffle = (split == 'train')
        dataloaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=(num_workers > 0)
        )
    
    return dataloaders