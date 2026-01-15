#!/usr/bin/env python3
"""
Convert OCT pickle files to COCO format for MMDetection training.

Usage:
    python tools/pkl_to_coco.py --pkl_dir /path/to/pickle --output_dir data
"""

import argparse
import json
import pickle
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from collections import defaultdict
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets.oct_pkl_dataset import OCTPklDataset


def convert_bbox_to_coco(bbox_xyxy, img_width, img_height):
    """
    Convert bbox from [x1, y1, x2, y2] pixel coords to COCO format [x, y, w, h].
    
    Args:
        bbox_xyxy: np.array of shape (4,) with [x1, y1, x2, y2] in pixels
        img_width: Image width
        img_height: Image height
    
    Returns:
        bbox_xywh: list [x, y, w, h] in COCO format
    """
    x1, y1, x2, y2 = bbox_xyxy
    
    # Clip to image boundaries
    x1 = max(0, min(x1, img_width))
    x2 = max(0, min(x2, img_width))
    y1 = max(0, min(y1, img_height))
    y2 = max(0, min(y2, img_height))
    
    # Convert to COCO format [x, y, w, h]
    x = float(x1)
    y = float(y1)
    w = float(x2 - x1)
    h = float(y2 - y1)
    
    return [x, y, w, h]


def create_coco_dataset(
    dataset: OCTPklDataset,
    indices: list,
    output_image_dir: Path,
    split_name: str,
):
    """
    Create COCO format dataset from OCTPklDataset.
    
    Args:
        dataset: OCTPklDataset instance
        indices: List of sample indices for this split
        output_image_dir: Directory to save images
        split_name: 'train', 'val', or 'test'
    
    Returns:
        coco_dict: COCO format dictionary
    """
    output_image_dir.mkdir(parents=True, exist_ok=True)
    
    # COCO categories
    # Label 0 (fovea) -> category_id 1
    # Label 1 (lesion) -> category_id 2
    categories = [
        {"id": 1, "name": "fovea", "supercategory": "anatomical"},
        {"id": 2, "name": "lesion", "supercategory": "pathological"},
    ]
    
    images = []
    annotations = []
    annotation_id = 1
    
    print(f"\nProcessing {split_name} split ({len(indices)} samples)...")
    
    # Statistics
    stats = {
        'total_samples': len(indices),
        'samples_with_fovea': 0,
        'samples_with_lesion': 0,
        'samples_with_no_boxes': 0,
        'total_fovea_boxes': 0,
        'total_lesion_boxes': 0,
    }
    
    for idx in tqdm(indices, desc=f"Converting {split_name}"):
        sample = dataset[idx]
        
        image_tensor = sample['image']  # (3, H, W)
        bboxes = sample['bboxes']  # (N, 4) pixel coords [x1, y1, x2, y2]
        labels = sample['labels']  # (N,)
        image_id = sample['image_id']
        
        # Convert image tensor to numpy and save as PNG
        # Tensor is (3, H, W), need (H, W, 3) for PIL
        img_np = image_tensor.numpy().transpose(1, 2, 0)  # (H, W, 3)
        img_np = (img_np * 255).astype(np.uint8)  # Convert to [0, 255]
        
        # Save image
        img_filename = f"{image_id}.png"
        img_path = output_image_dir / img_filename
        Image.fromarray(img_np).save(img_path)
        
        # Get image dimensions
        height, width = img_np.shape[:2]
        
        # Add image info
        images.append({
            "id": len(images) + 1,
            "file_name": img_filename,
            "width": width,
            "height": height,
        })
        
        image_db_id = len(images)  # Current image ID
        
        # Track statistics
        if len(bboxes) == 0:
            stats['samples_with_no_boxes'] += 1
        
        has_fovea = False
        has_lesion = False
        
        # Add annotations
        for bbox, label in zip(bboxes, labels):
            # Convert label: 0->1 (fovea), 1->2 (lesion)
            category_id = int(label) + 1
            
            # Convert bbox to COCO format
            bbox_coco = convert_bbox_to_coco(bbox, width, height)
            
            # Skip invalid boxes (zero area)
            if bbox_coco[2] <= 0 or bbox_coco[3] <= 0:
                continue
            
            # Calculate area
            area = bbox_coco[2] * bbox_coco[3]
            
            annotations.append({
                "id": annotation_id,
                "image_id": image_db_id,
                "category_id": category_id,
                "bbox": bbox_coco,
                "area": area,
                "iscrowd": 0,
            })
            annotation_id += 1
            
            # Update statistics
            if label == 0:
                has_fovea = True
                stats['total_fovea_boxes'] += 1
            elif label == 1:
                has_lesion = True
                stats['total_lesion_boxes'] += 1
        
        if has_fovea:
            stats['samples_with_fovea'] += 1
        if has_lesion:
            stats['samples_with_lesion'] += 1
    
    # Print statistics
    print(f"\n{split_name.upper()} Statistics:")
    print(f"  Total samples: {stats['total_samples']}")
    print(f"  Samples with fovea: {stats['samples_with_fovea']} ({stats['samples_with_fovea']/stats['total_samples']*100:.1f}%)")
    print(f"  Samples with lesion: {stats['samples_with_lesion']} ({stats['samples_with_lesion']/stats['total_samples']*100:.1f}%)")
    print(f"  Samples with no boxes: {stats['samples_with_no_boxes']} ({stats['samples_with_no_boxes']/stats['total_samples']*100:.1f}%)")
    print(f"  Total fovea boxes: {stats['total_fovea_boxes']}")
    print(f"  Total lesion boxes: {stats['total_lesion_boxes']}")
    print(f"  Total annotations: {len(annotations)}")
    
    # Create COCO dict
    coco_dict = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    
    return coco_dict, stats


def main():
    parser = argparse.ArgumentParser(description="Convert OCT pickle files to COCO format")
    parser.add_argument("--pkl_dir", type=str, default="/home/suraj/Data/Nemours/pickle",
                        help="Directory containing pickle files")
    parser.add_argument("--output_dir", type=str, default="data",
                        help="Output directory for COCO files and images")
    parser.add_argument("--train_ratio", type=float, default=0.7,
                        help="Training set ratio")
    parser.add_argument("--val_ratio", type=float, default=0.15,
                        help="Validation set ratio")
    parser.add_argument("--test_ratio", type=float, default=0.15,
                        help="Test set ratio")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for patient split")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create dataset
    print(f"Loading dataset from {args.pkl_dir}...")
    dataset = OCTPklDataset(args.pkl_dir)
    
    # Get patient-based split
    train_indices, val_indices, test_indices = dataset.get_patient_split(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    
    # Convert each split
    all_stats = {}
    
    for split_name, indices in [
        ('train', train_indices),
        ('val', val_indices),
        ('test', test_indices),
    ]:
        # Create output directories
        image_dir = output_dir / 'images' / split_name
        coco_dir = output_dir / 'coco'
        coco_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert to COCO
        coco_dict, stats = create_coco_dataset(
            dataset, indices, image_dir, split_name
        )
        
        # Save COCO JSON
        coco_json_path = coco_dir / f"{split_name}.json"
        with open(coco_json_path, 'w') as f:
            json.dump(coco_dict, f, indent=2)
        
        print(f"✓ Saved {coco_json_path}")
        all_stats[split_name] = stats
    
    # Save overall statistics
    stats_path = output_dir / 'dataset_statistics.json'
    with open(stats_path, 'w') as f:
        json.dump(all_stats, f, indent=2)
    print(f"\n✓ Saved statistics to {stats_path}")
    
    print("\n" + "="*80)
    print("COCO conversion complete!")
    print("="*80)
    print(f"Images saved to: {output_dir / 'images'}")
    print(f"COCO JSONs saved to: {output_dir / 'coco'}")


if __name__ == "__main__":
    main()
