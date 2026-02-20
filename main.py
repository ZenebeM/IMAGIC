"""
Main entry point for DIME-Net
Command line interface for training and evaluation
"""

import argparse
import torch
from pathlib import Path
import json
import sys

from config.base_config import BaseConfig
from config.model_config import ModelConfig
from config.train_config import TrainingConfig
from data.datasets import create_data_loaders
from models.dime_net import DIMENet
from training.trainer import DIMENetTrainer
from evaluation.evaluator import ComprehensiveEvaluator
from utils.reproducibility import set_random_seeds
from experiments.ablation_study import run_ablation_study
from experiments.cross_validation import run_cross_validation


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="IMAGIC: Interpretable Multimodal Fusion Framework"
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "evaluate", "ablation", "crossval"],
        default="train",
        help="Mode: train, evaluate, ablation, or crossval"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--data_root",
        type=str,
        default="./data",
        help="Root directory for data"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results",
        help="Output directory for results"
    )
    
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint for evaluation"
    )
    
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=100,
        help="Number of training epochs"
    )
    
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size"
    )
    
    parser.add_argument(
        "--num_folds",
        type=int,
        default=5,
        help="Number of folds for cross-validation"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    
    return parser.parse_args()


def create_config(args):
    """Create configuration from arguments"""
    # Base configuration
    base_config = BaseConfig(
        data_root=Path(args.data_root),
        output_dir=Path(args.output_dir),
        seed=args.seed
    )
    
    # Model configuration
    model_config = ModelConfig()
    
    # Training configuration
    train_config = TrainingConfig(
        batch_size=args.batch_size,
        num_epochs=args.num_epochs
    )
    
    # Combine configurations
    config = {
        "base": base_config.to_dict(),
        "model": model_config.__dict__,
        "training": train_config.__dict__
    }
    
    # Load from file if provided
    if args.config:
        with open(args.config, 'r') as f:
            loaded_config = json.load(f)
            config.update(loaded_config)
    
    return config


def train_model(config):
    """Train DIME-Net model"""
    print("="*60)
    print("DIME-NET TRAINING")
    print("="*60)
    
    # Set random seeds
    set_random_seeds(config["base"]["seed"])
    
    # Create data loaders
    print("\nLoading data...")
    dataloaders = create_data_loaders(
        data_root=Path(config["base"]["data_root"]),
        batch_size=config["training"]["batch_size"],
        modality_dropout=config["training"]["modality_dropout"]["enable"]
    )
    
    # Create model
    print("\nCreating model...")
    model = DIMENet(
        num_classes=config["base"]["num_classes"],
        model_config=config["model"],
        loss_weights=config["model"]["loss_weights"]
    )
    
    # Create trainer
    trainer = DIMENetTrainer(
        model=model,
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        config=config["training"],
        device=torch.device(config["base"]["device"])
    )
    
    # Train model
    print("\nStarting training...")
    history = trainer.train()
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    results = trainer.evaluate(dataloaders["test"])
    
    # Save results
    output_dir = Path(config["base"]["output_dir"])
    results_path = output_dir / "training_results.json"
    
    with open(results_path, 'w') as f:
        json.dump({
            "config": config,
            "history": history,
            "test_results": results,
            "model_summary": model.count_parameters()
        }, f, indent=2)
    
    print(f"\nResults saved to: {results_path}")
    
    return trainer, results


def evaluate_model(config, checkpoint_path):
    """Evaluate trained DIME-Net model"""
    print("="*60)
    print("DIME-NET EVALUATION")
    print("="*60)
    
    # Set random seeds
    set_random_seeds(config["base"]["seed"])
    
    # Load data
    print("\nLoading data...")
    dataloaders = create_data_loaders(
        data_root=Path(config["base"]["data_root"]),
        batch_size=config["training"]["batch_size"],
        modality_dropout=False  # No dropout during evaluation
    )
    
    # Load model from checkpoint
    print(f"\nLoading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    
    model = DIMENet(
        num_classes=config["base"]["num_classes"],
        model_config=config["model"]
    )
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    # Create evaluator
    evaluator = ComprehensiveEvaluator(
        model=model,
        config=config,
        device=torch.device(config["base"]["device"])
    )
    
    # Run comprehensive evaluation
    print("\nRunning comprehensive evaluation...")
    results = evaluator.evaluate_comprehensive(
        test_loader=dataloaders["test"],
        class_names=config["base"]["class_names"]
    )
    
    # Save results
    output_dir = Path(config["base"]["output_dir"])
    results_path = output_dir / "evaluation_results.json"
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print(f"\nEvaluation Results:")
    print(f"  Accuracy: {results['metrics']['accuracy']:.4f}")
    print(f"  F1-Score: {results['metrics']['f1_score']:.4f}")
    print(f"  AUC-ROC: {results['metrics']['auc_roc']:.4f}")
    
    print(f"\nModality Importance:")
    for modality, importance in results["modality_importance"].items():
        print(f"  {modality}: {importance:.4f}")
    
    print(f"\nComplete results saved to: {results_path}")
    
    return results


def main():
    """Main function"""
    args = parse_args()
    
    # Create configuration
    config = create_config(args)
    
    if args.mode == "train":
        # Training mode
        trainer, results = train_model(config)
        
    elif args.mode == "evaluate":
        # Evaluation mode
        if not args.checkpoint:
            print("Error: Checkpoint path required for evaluation mode")
            sys.exit(1)
        
        results = evaluate_model(config, args.checkpoint)
        
    elif args.mode == "ablation":
        # Ablation study
        print("="*60)
        print("DIME-NET ABLATION STUDY")
        print("="*60)
        
        ablation_results = run_ablation_study(config, args.num_folds)
        
        # Save results
        output_dir = Path(config["base"]["output_dir"])
        results_path = output_dir / "ablation_study_results.json"
        
        with open(results_path, 'w') as f:
            json.dump(ablation_results, f, indent=2)
        
        print(f"\nAblation study results saved to: {results_path}")
        
    elif args.mode == "crossval":
        # Cross-validation
        print("="*60)
        print("DIME-NET CROSS-VALIDATION")
        print("="*60)
        
        cv_results = run_cross_validation(config, args.num_folds)
        
        # Save results
        output_dir = Path(config["base"]["output_dir"])
        results_path = output_dir / "cross_validation_results.json"
        
        with open(results_path, 'w') as f:
            json.dump(cv_results, f, indent=2)
        
        print(f"\nCross-validation results saved to: {results_path}")
        
    else:
        print(f"Unknown mode: {args.mode}")
        sys.exit(1)
    
    print("\n" + "="*60)
    print("COMPLETED SUCCESSFULLY")
    print("="*60)


if __name__ == "__main__":
    main()