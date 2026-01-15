#!/usr/bin/env python3
"""
Visualize bounding boxes overlaid on OCT images to verify correctness.

Usage:
    python tools/visualize_bboxes.py --num_samples 10
"""

import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets.oct_pkl_dataset import OCTPklDataset


def visualize_sample(dataset, idx, save_dir=None):
    """Visualize a single sample with bboxes overlaid."""
    sample = dataset[idx]
    
    img = sample['image'].numpy().transpose(1, 2, 0)  # (H, W, 3)
    bboxes = sample['bboxes']  # (N, 4) pixel coords [x1, y1, x2, y2]
    labels = sample['labels']  # (N,)
    image_id = sample['image_id']
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.imshow(img, cmap='gray')
    
    # Define colors for each class
    colors = {0: 'red', 1: 'blue'}  # 0=fovea (red), 1=lesion (blue)
    label_names = {0: 'fovea', 1: 'lesion'}
    
    # Draw bboxes
    for bbox, label in zip(bboxes, labels):
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        
        color = colors.get(label, 'green')
        label_name = label_names.get(label, f'class_{label}')
        
        # Draw rectangle
        rect = patches.Rectangle(
            (x1, y1), width, height,
            linewidth=2, edgecolor=color, facecolor='none'
        )
        ax.add_patch(rect)
        
        # Add label text
        ax.text(
            x1, y1 - 5, label_name,
            color=color, fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7)
        )
    
    ax.set_title(f"Image: {image_id} | Boxes: {len(bboxes)}", fontsize=12)
    ax.axis('off')
    
    plt.tight_layout()
    
    if save_dir:
        save_path = Path(save_dir) / f"{image_id}_bbox_viz.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize OCT bboxes")
    parser.add_argument("--pkl_dir", type=str, default="/home/suraj/Data/Nemours/pickle",
                        help="Directory containing pickle files")
    parser.add_argument("--num_samples", type=int, default=10,
                        help="Number of samples to visualize")
    parser.add_argument("--save_dir", type=str, default="results/bbox_visualizations",
                        help="Directory to save visualizations")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling")
    args = parser.parse_args()
    
    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Load dataset
    print(f"Loading dataset from {args.pkl_dir}...")
    dataset = OCTPklDataset(args.pkl_dir)
    
    # Find samples with annotations
    print("Finding samples with annotations...")
    samples_with_boxes = []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        if len(sample['bboxes']) > 0:
            samples_with_boxes.append(idx)
        if len(samples_with_boxes) >= args.num_samples * 2:
            break
    
    print(f"Found {len(samples_with_boxes)} samples with annotations")
    
    # Sample random indices
    np.random.seed(args.seed)
    if len(samples_with_boxes) > args.num_samples:
        selected_indices = np.random.choice(
            samples_with_boxes, args.num_samples, replace=False
        )
    else:
        selected_indices = samples_with_boxes
    
    # Visualize samples
    print(f"\nVisualizing {len(selected_indices)} samples...")
    for i, idx in enumerate(selected_indices):
        print(f"  [{i+1}/{len(selected_indices)}] Sample {idx}")
        visualize_sample(dataset, idx, save_dir=save_dir)
    
    print(f"\n✓ Visualizations saved to {save_dir}")
    print("\nPlease review the visualizations to verify that bounding boxes")
    print("are correctly overlaid on the images before proceeding with training.")


if __name__ == "__main__":
    main()
