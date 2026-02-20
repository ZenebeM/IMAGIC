"""
Main trainer for DIME-Net with comprehensive logging and monitoring
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

from ..models.dime_net import DIMENet
from ..evaluation.metrics import calculate_metrics
from ..utils.logger import TrainingLogger
from ..utils.reproducibility import set_random_seeds


class DIMENetTrainer:
    """
    Trainer for DIME-Net with comprehensive functionality
    
    Features:
    - Training with validation
    - Early stopping
    - Model checkpointing
    - Learning rate scheduling
    - Comprehensive logging
    - Modality dropout for robustness
    """
    
    def __init__(
        self,
        model: DIMENet,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        device: Optional[torch.device] = None
    ):
        """
        Initialize trainer
        
        Args:
            model: DIME-Net model
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Training configuration
            device: Device to train on
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # Device setup
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        self.model.to(self.device)
        
        # Optimizer setup
        self.optimizer = self._setup_optimizer()
        
        # Learning rate scheduler
        self.scheduler = self._setup_scheduler()
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss(label_smoothing=config.get("label_smoothing", 0.1))
        
        # Training history
        self.history = {
            "train_loss": [], "val_loss": [],
            "train_acc": [], "val_acc": [],
            "train_auc": [], "val_auc": [],
            "modality_weights": {"endoscopy": [], "ct": [], "histopathology": []},
            "learning_rates": []
        }
        
        # Best model tracking
        self.best_val_acc = 0.0
        self.best_val_loss = float("inf")
        self.best_epoch = -1
        
        # Early stopping
        self.patience_counter = 0
        
        # Logger
        self.logger = TrainingLogger(
            log_dir=config.get("log_dir", Path("./logs")),
            experiment_id=config.get("experiment_id", "DIME-Net")
        )
        
        # Save configuration
        self.logger.log_config(config)
        
        print(f"Initialized DIME-Net Trainer on {self.device}")
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
    
    def _setup_optimizer(self) -> torch.optim.Optimizer:
        """Setup optimizer based on configuration"""
        optimizer_name = self.config.get("optimizer", "AdamW")
        lr = self.config.get("learning_rate", 1e-4)
        weight_decay = self.config.get("weight_decay", 1e-4)
        
        if optimizer_name == "AdamW":
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                betas=(0.9, 0.999),
                eps=1e-8
            )
        elif optimizer_name == "Adam":
            return torch.optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_name == "SGD":
            return torch.optim.SGD(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                momentum=0.9,
                nesterov=True
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    def _setup_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """Setup learning rate scheduler"""
        scheduler_name = self.config.get("scheduler", None)
        
        if scheduler_name == "CosineAnnealingWarmRestarts":
            return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=self.config.get("scheduler_params", {}).get("T_0", 10),
                T_mult=self.config.get("scheduler_params", {}).get("T_mult", 2),
                eta_min=self.config.get("scheduler_params", {}).get("eta_min", 1e-6)
            )
        elif scheduler_name == "ReduceLROnPlateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="max",
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        else:
            return None
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch
        
        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} [Train]")
        
        for batch_idx, (endo, ct, histo, labels, _) in enumerate(pbar):
            # Move to device
            endo = endo.to(self.device)
            ct = ct.to(self.device)
            histo = histo.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            output = self.model(endo, ct, histo)
            
            # Compute total loss
            loss, loss_components = self.model.compute_total_loss(output, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.get("gradient_clip", 1.0)
            )
            
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            
            # Predictions
            _, preds = torch.max(output["logits"], 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({
                "Loss": f"{loss.item():.4f}",
                "CE": f"{loss_components['ce_loss'].item():.4f}",
                "MC": f"{loss_components['mc_loss'].item():.4f}",
                "ER": f"{loss_components['er_loss'].item():.4f}"
            })
            
            # Log modality weights periodically
            if batch_idx % 10 == 0:
                weights = output["modality_weights"].mean(dim=0).detach().cpu()
                self.history["modality_weights"]["endoscopy"].append(weights[0].item())
                self.history["modality_weights"]["ct"].append(weights[1].item())
                self.history["modality_weights"]["histopathology"].append(weights[2].item())
        
        # Calculate epoch metrics
        epoch_loss = total_loss / len(self.train_loader)
        metrics = calculate_metrics(np.array(all_targets), np.array(all_preds))
        
        return {
            "loss": epoch_loss,
            "accuracy": metrics["accuracy"],
            "auc_roc": metrics.get("auc_roc", 0.0)
        }
    
    def validate(self, epoch: int) -> Dict[str, float]:
        """
        Validate model
        
        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        all_probs = []
        
        with torch.no_grad():
            for endo, ct, histo, labels, _ in tqdm(self.val_loader, 
                                                  desc=f"Epoch {epoch+1} [Val]"):
                # Move to device
                endo = endo.to(self.device)
                ct = ct.to(self.device)
                histo = histo.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                output = self.model(endo, ct, histo)
                
                # Compute loss
                loss, _ = self.model.compute_total_loss(output, labels)
                total_loss += loss.item()
                
                # Store predictions
                probs = output["probabilities"]
                _, preds = torch.max(probs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        epoch_loss = total_loss / len(self.val_loader)
        metrics = calculate_metrics(
            np.array(all_targets), 
            np.array(all_preds),
            np.array(all_probs)
        )
        
        return {
            "loss": epoch_loss,
            "accuracy": metrics["accuracy"],
            "auc_roc": metrics.get("auc_roc", 0.0),
            "precision": metrics.get("precision", 0.0),
            "recall": metrics.get("recall", 0.0),
            "f1_score": metrics.get("f1_score", 0.0)
        }
    
    def train(self, num_epochs: Optional[int] = None) -> Dict[str, List[float]]:
        """
        Main training loop
        
        Args:
            num_epochs: Number of epochs to train
            
        Returns:
            Training history
        """
        if num_epochs is None:
            num_epochs = self.config.get("num_epochs", 100)
        
        min_epochs = self.config.get("min_epochs", 20)
        patience = self.config.get("patience", 15)
        
        print(f"\nStarting training for {num_epochs} epochs")
        print("-" * 50)
        
        for epoch in range(num_epochs):
            # Training phase
            train_metrics = self.train_epoch(epoch)
            
            # Validation phase
            val_metrics = self.validate(epoch)
            
            # Update learning rate
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["accuracy"])
                else:
                    self.scheduler.step()
            
            # Store history
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            self.history["val_acc"].append(val_metrics["accuracy"])
            self.history["train_auc"].append(train_metrics["auc_roc"])
            self.history["val_auc"].append(val_metrics["auc_roc"])
            self.history["learning_rates"].append(self.optimizer.param_groups[0]["lr"])
            
            # Log epoch results
            self.logger.log_epoch(
                epoch=epoch,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                learning_rate=self.optimizer.param_groups[0]["lr"]
            )
            
            # Print epoch summary
            print(f"\nEpoch {epoch+1}/{num_epochs}:")
            print(f"  Train Loss: {train_metrics['loss']:.4f}, "
                  f"Acc: {train_metrics['accuracy']:.4f}, "
                  f"AUC: {train_metrics['auc_roc']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}, "
                  f"Acc: {val_metrics['accuracy']:.4f}, "
                  f"AUC: {val_metrics['auc_roc']:.4f}")
            print(f"  Learning Rate: {self.optimizer.param_groups[0]['lr']:.2e}")
            
            # Check for improvement
            if val_metrics["accuracy"] > self.best_val_acc:
                self.best_val_acc = val_metrics["accuracy"]
                self.best_val_loss = val_metrics["loss"]
                self.best_epoch = epoch
                self.patience_counter = 0
                
                # Save best model
                self.save_checkpoint(epoch, is_best=True)
                print(f"  ✓ New best model saved (Acc: {val_metrics['accuracy']:.4f})")
            else:
                self.patience_counter += 1
                print(f"  No improvement for {self.patience_counter} epochs")
            
            # Save periodic checkpoint
            if (epoch + 1) % self.config.get("checkpoint_frequency", 10) == 0:
                self.save_checkpoint(epoch)
            
            # Early stopping
            if (self.patience_counter >= patience and 
                epoch >= min_epochs and 
                self.config.get("early_stopping", True)):
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break
        
        print(f"\nTraining completed. Best validation accuracy: {self.best_val_acc:.4f} "
              f"at epoch {self.best_epoch+1}")
        
        # Load best model for final evaluation
        self.load_best_model()
        
        return self.history
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "history": self.history,
            "best_val_acc": self.best_val_acc,
            "config": self.config
        }
        
        checkpoint_dir = self.config.get("checkpoint_dir", Path("./checkpoints"))
        
        if is_best:
            checkpoint_path = checkpoint_dir / "best_model.pth"
        else:
            checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pth"
        
        torch.save(checkpoint, checkpoint_path)
        self.logger.log_checkpoint(checkpoint_path, epoch, is_best)
    
    def load_checkpoint(self, checkpoint_path: Path):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        if self.scheduler and checkpoint["scheduler_state_dict"]:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        self.history = checkpoint["history"]
        self.best_val_acc = checkpoint["best_val_acc"]
        
        print(f"Loaded checkpoint from {checkpoint_path}")
    
    def load_best_model(self):
        """Load the best saved model"""
        best_model_path = self.config.get("checkpoint_dir", Path("./checkpoints")) / "best_model.pth"
        
        if best_model_path.exists():
            checkpoint = torch.load(best_model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"Loaded best model from epoch {checkpoint['epoch']+1}")
        else:
            print("No best model found, using current model")
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, Any]:
        """
        Evaluate model on test set
        
        Returns:
            Dictionary with evaluation results
        """
        self.model.eval()
        all_preds = []
        all_targets = []
        all_probs = []
        all_weights = []
        
        with torch.no_grad():
            for endo, ct, histo, labels, _ in tqdm(test_loader, desc="Evaluating"):
                endo = endo.to(self.device)
                ct = ct.to(self.device)
                histo = histo.to(self.device)
                
                output = self.model(endo, ct, histo)
                
                probs = output["probabilities"]
                preds = torch.argmax(probs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())
                all_weights.extend(output["modality_weights"].cpu().numpy())
        
        # Calculate metrics
        metrics = calculate_metrics(
            np.array(all_targets),
            np.array(all_preds),
            np.array(all_probs)
        )
        
        # Modality importance
        avg_weights = np.mean(all_weights, axis=0)
        modality_importance = {
            "endoscopy": float(avg_weights[0]),
            "ct": float(avg_weights[1]),
            "histopathology": float(avg_weights[2])
        }
        
        results = {
            "metrics": metrics,
            "modality_importance": modality_importance,
            "predictions": {
                "true_labels": all_targets,
                "predicted_labels": all_preds,
                "probabilities": all_probs
            }
        }
        
        return results