"""
Logging utilities for DIME-Net
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
import pandas as pd
import matplotlib.pyplot as plt


class TrainingLogger:
    """Logger for training experiments"""
    
    def __init__(self, log_dir: Path, experiment_id: str):
        self.log_dir = Path(log_dir) / experiment_id
        self.experiment_id = experiment_id
        self.log_file = self.log_dir / "training_log.json"
        
        # Create directory
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize log
        self.log = {
            "experiment_id": experiment_id,
            "start_time": datetime.now().isoformat(),
            "config": {},
            "epochs": []
        }
    
    def log_config(self, config: Dict[str, Any]):
        """Log configuration"""
        self.log["config"] = config
        self._save_log()
    
    def log_epoch(self, epoch: int, train_metrics: Dict[str, float], 
                  val_metrics: Dict[str, float], learning_rate: float):
        """Log epoch results"""
        epoch_log = {
            "epoch": epoch,
            "timestamp": datetime.now().isoformat(),
            "learning_rate": learning_rate,
            "train": train_metrics,
            "val": val_metrics
        }
        
        self.log["epochs"].append(epoch_log)
        self._save_log()
    
    def log_checkpoint(self, checkpoint_path: Path, epoch: int, is_best: bool):
        """Log checkpoint information"""
        checkpoint_log = {
            "path": str(checkpoint_path),
            "epoch": epoch,
            "is_best": is_best,
            "timestamp": datetime.now().isoformat()
        }
        
        if "checkpoints" not in self.log:
            self.log["checkpoints"] = []
        
        self.log["checkpoints"].append(checkpoint_log)
        self._save_log()
    
    def _save_log(self):
        """Save log to file"""
        with open(self.log_file, 'w') as f:
            json.dump(self.log, f, indent=2)
    
    def plot_training_history(self, save_path: Optional[Path] = None):
        """Plot training history"""
        if not self.log["epochs"]:
            return
        
        # Convert to DataFrame
        df = pd.DataFrame([
            {
                "epoch": e["epoch"],
                "train_loss": e["train"]["loss"],
                "val_loss": e["val"]["loss"],
                "train_acc": e["train"]["accuracy"],
                "val_acc": e["val"]["accuracy"],
                "train_auc": e["train"]["auc_roc"],
                "val_auc": e["val"]["auc_roc"],
                "lr": e["learning_rate"]
            }
            for e in self.log["epochs"]
        ])
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Loss plot
        axes[0, 0].plot(df["epoch"], df["train_loss"], label="Train")
        axes[0, 0].plot(df["epoch"], df["val_loss"], label="Validation")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].set_title("Training and Validation Loss")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy plot
        axes[0, 1].plot(df["epoch"], df["train_acc"], label="Train")
        axes[0, 1].plot(df["epoch"], df["val_acc"], label="Validation")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Accuracy")
        axes[0, 1].set_title("Training and Validation Accuracy")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # AUC plot
        axes[1, 0].plot(df["epoch"], df["train_auc"], label="Train")
        axes[1, 0].plot(df["epoch"], df["val_auc"], label="Validation")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("AUC-ROC")
        axes[1, 0].set_title("Training and Validation AUC")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Learning rate plot
        axes[1, 1].plot(df["epoch"], df["lr"], color="purple")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("Learning Rate")
        axes[1, 1].set_title("Learning Rate Schedule")
        axes[1, 1].set_yscale("log")
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(f"DIME-Net Training History: {self.experiment_id}", 
                    fontsize=16, fontweight="bold")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()