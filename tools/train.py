#!/usr/bin/env python3
"""
Training script for DINO-DETR OCT detection.
Supports single-GPU and multi-GPU training with MMDetection.
"""

import argparse
import os
import os.path as osp
import json
from datetime import datetime

from mmengine.config import Config, DictAction
from mmengine.runner import Runner


def parse_args():
    parser = argparse.ArgumentParser(description='Train DINO detector')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--resume',
        nargs='?',
        type=str,
        const='auto',
        help='If specify checkpoint path, resume from it, while if not '
        'specify, try to auto resume from the latest checkpoint '
        'in the work directory.')
    parser.add_argument(
        '--amp',
        action='store_true',
        default=False,
        help='enable automatic-mixed-precision training')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def save_hyperparameters(cfg, work_dir):
    """Save training hyperparameters to JSON file."""
    hyperparams = {
        'model': 'DINO-4scale-R50',
        'num_classes': cfg.model.bbox_head.num_classes,
        'classes': cfg.metainfo['classes'],
        'max_epochs': cfg.train_cfg.max_epochs,
        'batch_size': cfg.train_dataloader.batch_size,
        'learning_rate': cfg.optim_wrapper.optimizer.lr,
        'weight_decay': cfg.optim_wrapper.optimizer.weight_decay,
        'optimizer': cfg.optim_wrapper.optimizer.type,
        'lr_schedule': 'MultiStepLR',
        'milestones': cfg.param_scheduler[0].milestones,
        'input_size': '640x640',
        'horizontal_flip': False,
        'train_samples': 8805,
        'val_samples': 1877,
        'test_samples': 1941,
        'data_root': cfg.data_root,
        'timestamp': datetime.now().isoformat(),
    }
    
    os.makedirs(work_dir, exist_ok=True)
    with open(osp.join(work_dir, 'hyperparameters.json'), 'w') as f:
        json.dump(hyperparams, f, indent=2)
    
    print(f"\nHyperparameters saved to: {osp.join(work_dir, 'hyperparameters.json')}")


def main():
    args = parse_args()

    # Load config
    cfg = Config.fromfile(args.config)
    
    # Merge CLI arguments into config
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    
    # Set work_dir
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])
    
    # Enable automatic mixed precision training
    if args.amp:
        optim_wrapper = cfg.optim_wrapper.get('type', 'OptimWrapper')
        assert optim_wrapper in ['OptimWrapper', 'AmpOptimWrapper'], \
            '`--amp` is not supported for semi-supervised detection'
        cfg.optim_wrapper.type = 'AmpOptimWrapper'
        cfg.optim_wrapper.loss_scale = 'dynamic'
    
    # Resume training
    if args.resume == 'auto':
        cfg.resume = True
        cfg.load_from = None
    elif args.resume is not None:
        cfg.resume = True
        cfg.load_from = args.resume
    
    # Save hyperparameters
    save_hyperparameters(cfg, cfg.work_dir)
    
    # Build the runner from config
    runner = Runner.from_cfg(cfg)
    
    # Start training
    print(f"\n{'='*80}")
    print(f"Starting training: {cfg.work_dir}")
    print(f"{'='*80}\n")
    
    runner.train()
    
    print(f"\n{'='*80}")
    print(f"Training completed!")
    print(f"Results saved to: {cfg.work_dir}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
