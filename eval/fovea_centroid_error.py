#!/usr/bin/env python3
"""
Custom evaluation metric: Fovea Centroid Error
Computes mean and median pixel distance between predicted and GT fovea centers.
"""

import argparse
import json
import numpy as np
from pathlib import Path
from pycocotools.coco import COCO


def compute_centroid(bbox):
    """Compute centroid of bbox in [x, y, w, h] format."""
    x, y, w, h = bbox
    cx = x + w / 2
    cy = y + h / 2
    return cx, cy


def compute_centroid_error(pred_json, gt_json, fovea_category_id=1):
    """
    Compute fovea centroid error between predictions and ground truth.
    
    Args:
        pred_json: Path to predictions JSON (COCO format)
        gt_json: Path to ground truth JSON (COCO format)
        fovea_category_id: Category ID for fovea (default: 1)
    
    Returns:
        dict: Statistics including mean, median, std of centroid errors
    """
    # Load ground truth
    coco_gt = COCO(gt_json)
    
    # Load predictions
    with open(pred_json, 'r') as f:
        predictions = json.load(f)
    
    # Group predictions by image_id
    pred_by_image = {}
    for pred in predictions:
        img_id = pred['image_id']
        if img_id not in pred_by_image:
            pred_by_image[img_id] = []
        pred_by_image[img_id].append(pred)
    
    errors = []
    matched_images = 0
    missing_gt = 0
    missing_pred = 0
    
    # Iterate through all images
    for img_id in coco_gt.getImgIds():
        # Get GT fovea annotations for this image
        ann_ids = coco_gt.getAnnIds(imgIds=img_id, catIds=fovea_category_id)
        gt_anns = coco_gt.loadAnns(ann_ids)
        
        if len(gt_anns) == 0:
            continue  # No GT fovea in this image
        
        # Should only be 1 fovea per image
        assert len(gt_anns) == 1, f"Image {img_id} has {len(gt_anns)} fovea annotations"
        gt_bbox = gt_anns[0]['bbox']
        gt_cx, gt_cy = compute_centroid(gt_bbox)
        
        # Get predicted fovea for this image
        if img_id not in pred_by_image:
            missing_pred += 1
            continue
        
        # Filter predictions for fovea category
        fovea_preds = [p for p in pred_by_image[img_id] if p['category_id'] == fovea_category_id]
        
        if len(fovea_preds) == 0:
            missing_pred += 1
            continue
        
        # Take highest confidence prediction
        fovea_preds.sort(key=lambda x: x['score'], reverse=True)
        pred_bbox = fovea_preds[0]['bbox']
        pred_cx, pred_cy = compute_centroid(pred_bbox)
        
        # Compute Euclidean distance
        error = np.sqrt((pred_cx - gt_cx)**2 + (pred_cy - gt_cy)**2)
        errors.append(error)
        matched_images += 1
    
    # Compute statistics
    if len(errors) == 0:
        return {
            'mean_error': 0.0,
            'median_error': 0.0,
            'std_error': 0.0,
            'min_error': 0.0,
            'max_error': 0.0,
            'matched_images': 0,
            'missing_gt': missing_gt,
            'missing_pred': missing_pred,
        }
    
    errors = np.array(errors)
    
    return {
        'mean_error': float(np.mean(errors)),
        'median_error': float(np.median(errors)),
        'std_error': float(np.std(errors)),
        'min_error': float(np.min(errors)),
        'max_error': float(np.max(errors)),
        'matched_images': matched_images,
        'missing_gt': missing_gt,
        'missing_pred': missing_pred,
        'all_errors': errors.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description='Compute fovea centroid error')
    parser.add_argument('--pred_json', required=True, help='Path to predictions JSON')
    parser.add_argument('--gt_json', required=True, help='Path to ground truth JSON')
    parser.add_argument('--output', required=True, help='Path to save results JSON')
    parser.add_argument('--fovea_id', type=int, default=1, help='Fovea category ID')
    args = parser.parse_args()
    
    print(f"\nComputing fovea centroid error...")
    print(f"  Predictions: {args.pred_json}")
    print(f"  Ground truth: {args.gt_json}")
    
    results = compute_centroid_error(args.pred_json, args.gt_json, args.fovea_id)
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults:")
    print(f"  Mean error: {results['mean_error']:.2f} pixels")
    print(f"  Median error: {results['median_error']:.2f} pixels")
    print(f"  Std error: {results['std_error']:.2f} pixels")
    print(f"  Min error: {results['min_error']:.2f} pixels")
    print(f"  Max error: {results['max_error']:.2f} pixels")
    print(f"  Matched images: {results['matched_images']}")
    print(f"  Missing predictions: {results['missing_pred']}")
    print(f"\nResults saved to: {output_path}")


if __name__ == '__main__':
    main()
