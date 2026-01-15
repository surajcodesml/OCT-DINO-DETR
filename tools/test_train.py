#!/usr/bin/env python3
"""
Test training script for DINO-DETR OCT detection.
Runs a short training (2-3 epochs) to verify configuration and model learning.
"""

import argparse
import json
import os
from pathlib import Path
from mmengine.config import Config
from mmengine.runner import Runner


def main():
    parser = argparse.ArgumentParser(description='Test DINO training')
    parser.add_argument('--config', type=str, default='configs/oct_dino_r50.py',
                        help='Training config file')
    parser.add_argument('--work-dir', type=str, default='work_dirs/test_run',
                        help='Working directory for outputs')
    parser.add_argument('--epochs', type=int, default=2,
                        help='Number of epochs for test run')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device to use for training')
    args = parser.parse_args()
    
    # Load config
    cfg = Config.fromfile(args.config)
    
    # Override settings for test run
    cfg.work_dir = args.work_dir
    cfg.train_cfg.max_epochs = args.epochs
    cfg.train_cfg.val_interval = 1  # Validate every epoch for test
    cfg.default_hooks.checkpoint.interval = 1
    cfg.default_hooks.logger.interval = 10  # Log more frequently
    
    # Reduce batch size if needed for test
    cfg.train_dataloader.batch_size = 2
    
    # Save modified config
    os.makedirs(args.work_dir, exist_ok=True)
    cfg.dump(os.path.join(args.work_dir, 'config.py'))
    
    # Save hyperparameters to JSON
    hyperparams = {
        'model': 'DINO-4scale-R50',
        'num_classes': 2,
        'classes': ['fovea', 'lesion'],
        'max_epochs': args.epochs,
        'batch_size': cfg.train_dataloader.batch_size,
        'learning_rate': cfg.optim_wrapper.optimizer.lr,
        'weight_decay': cfg.optim_wrapper.optimizer.weight_decay,
        'optimizer': 'AdamW',
        'lr_schedule': 'MultiStepLR',
        'milestones': [40, 45],
        'input_size': '640x640',
        'horizontal_flip': False,
        'train_samples': 8805,
        'val_samples': 1877,
        'test_samples': 1941,
    }
    
    with open(os.path.join(args.work_dir, 'hyperparameters.json'), 'w') as f:
        json.dump(hyperparams, f, indent=2)
    
    print(f"\n{'='*80}")
    print("Starting test training run")
    print(f"{'='*80}")
    print(f"Config: {args.config}")
    print(f"Work dir: {args.work_dir}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {cfg.train_dataloader.batch_size}")
    print(f"Device: {args.device}")
    print(f"{'='*80}\n")
    
    # Build runner and start training
    runner = Runner.from_cfg(cfg)
    runner.train()
    
    print(f"\n{'='*80}")
    print("Test training completed!")
    print(f"{'='*80}")
    print(f"Check results in: {args.work_dir}")
    print(f"Hyperparameters saved to: {os.path.join(args.work_dir, 'hyperparameters.json')}")
    print(f"Training logs: {os.path.join(args.work_dir, 'vis_data')}")


if __name__ == '__main__':
    main()
