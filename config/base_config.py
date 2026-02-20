"""
Base configuration for DIME-Net
Following Engineering Applications of Artificial Intelligence standards
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import torch


@dataclass
class BaseConfig:
    """Base configuration class for DIME-Net"""
    
    # Experiment identification
    experiment_id: str = "DIME-Net_v1.0"
    project_name: str = "Dynamic Interpretable Multimodal Fusion Framework for GI Cancer Diagnosis"
    institution: str = "University of Electronic Science and Technology of China"
    
    # Reproducibility
    seed: int = 42
    deterministic: bool = True
    cudnn_benchmark: bool = False
    
    # Device configuration
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4
    pin_memory: bool = True
    
    # Path configuration
    data_root: Path = Path("./data")
    output_dir: Path = Path("./results")
    checkpoint_dir: Path = Path("./checkpoints")
    log_dir: Path = Path("./logs")
    
    # Medical imaging specifics
    modality_names: Tuple[str, ...] = ("endoscopy", "ct", "histopathology")
    class_names: Tuple[str, ...] = ("colorectal", "esophageal", "gastric", "liver", "pancreatic")
    num_classes: int = 5
    
    def __post_init__(self):
        """Validate and setup configuration"""
        self._create_directories()
        self._validate_parameters()
        
    def _create_directories(self):
        """Create necessary directories"""
        directories = [
            self.data_root,
            self.output_dir,
            self.checkpoint_dir,
            self.log_dir,
            self.output_dir / "models",
            self.output_dir / "plots",
            self.output_dir / "results",
            self.output_dir / "reports"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def _validate_parameters(self):
        """Validate configuration parameters"""
        assert self.num_classes >= 2, "Number of classes must be at least 2"
        assert len(self.modality_names) == 3, "Expected 3 modalities"
        
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary for logging"""
        return {
            k: str(v) if isinstance(v, Path) else v
            for k, v in self.__dict__.items()
            if not k.startswith('_')
        }
    
    def save(self, path: Path):
        """Save configuration to JSON file"""
        import json
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: Path):
        """Load configuration from JSON file"""
        import json
        with open(path, 'r') as f:
            config_dict = json.load(f)
        
        # Convert string paths back to Path objects
        for key, value in config_dict.items():
            if key.endswith('_dir') or key.endswith('_root'):
                config_dict[key] = Path(value)
        
        return cls(**config_dict)