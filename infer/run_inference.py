#!/usr/bin/env python3
"""
Inference script for DINO-DETR with constraint enforcement.
Runs inference on a directory of images and applies post-processing.
"""

import argparse
import json
import os
import os.path as osp
from pathlib import Path
from tqdm import tqdm
import cv2
import numpy as np

from mmengine.config import Config
from mmdet.apis import init_detector, inference_detector
from mmdet.utils import get_test_pipeline_cfg
from mmdet.structures import DetDataSample

from postprocess import postprocess_per_image


def parse_args():
    parser = argparse.ArgumentParser(description='Run inference with constraints')
    parser.add_argument('--config', required=True, help='Config file')
    parser.add_argument('--checkpoint', required=True, help='Checkpoint file')
    parser.add_argument('--img_dir', required=True, help='Directory of images')
    parser.add_argument('--output_dir', required=True, help='Output directory')
    parser.add_argument('--t_fovea', type=float, default=0.5, help='Fovea threshold')
    parser.add_argument('--t_lesion', type=float, default=0.5, help='Lesion threshold')
    parser.add_argument('--use_nms', action='store_true', help='Apply NMS before constraints')
    parser.add_argument('--nms_iou', type=float, default=0.5, help='NMS IoU threshold')
    parser.add_argument('--visualize', action='store_true', help='Save visualizations')
    parser.add_argument('--device', default='cuda:0', help='Device to use')
    return parser.parse_args()


def visualize_predictions(img_path, predictions, output_path, class_names):
    """Visualize predictions on image."""
    img = cv2.imread(img_path)
    
    colors = {
        1: (0, 0, 255),    # Fovea: Red
        2: (255, 0, 0),    # Lesion: Blue
    }
    
    for pred in predictions:
        bbox = pred['bbox']
        score = pred['score']
        cat_id = pred['category_id']
        
        x, y, w, h = bbox
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        
        color = colors.get(cat_id, (0, 255, 0))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        label = f"{class_names[cat_id-1]}: {score:.2f}"
        cv2.putText(img, label, (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    cv2.imwrite(output_path, img)


def main():
    args = parse_args()
    
    # Create output directories
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.visualize:
        vis_dir = output_dir / 'visualizations'
        vis_dir.mkdir(exist_ok=True)
    
    # Load config and model
    print(f"Loading model...")
    print(f"  Config: {args.config}")
    print(f"  Checkpoint: {args.checkpoint}")
    
    cfg = Config.fromfile(args.config)
    model = init_detector(cfg, args.checkpoint, device=args.device)
    
    class_names = cfg.metainfo['classes']
    
    # Get image files
    img_dir = Path(args.img_dir)
    img_files = sorted(list(img_dir.glob('*.png')) + list(img_dir.glob('*.jpg')))
    
    print(f"\nRunning inference on {len(img_files)} images...")
    print(f"  Fovea threshold: {args.t_fovea}")
    print(f"  Lesion threshold: {args.t_lesion}")
    print(f"  Use NMS: {args.use_nms}")
    
    all_predictions = []
    
    for img_file in tqdm(img_files, desc="Processing"):
        # Run inference
        result = inference_detector(model, str(img_file))
        
        # Extract predictions
        pred_instances = result.pred_instances
        bboxes = pred_instances.bboxes.cpu().numpy()
        scores = pred_instances.scores.cpu().numpy()
        labels = pred_instances.labels.cpu().numpy()
        
        # Convert to list of dicts
        predictions = []
        for bbox, score, label in zip(bboxes, scores, labels):
            x1, y1, x2, y2 = bbox
            w, h = x2 - x1, y2 - y1
            
            predictions.append({
                'bbox': [float(x1), float(y1), float(w), float(h)],
                'score': float(score),
                'category_id': int(label) + 1,  # COCO categories are 1-indexed
                'image_id': img_file.stem,
            })
        
        # Apply post-processing
        filtered = postprocess_per_image(
            predictions,
            t_fovea=args.t_fovea,
            t_lesion=args.t_lesion,
            use_nms=args.use_nms,
            nms_iou=args.nms_iou
        )
        
        all_predictions.extend(filtered)
        
        # Visualize
        if args.visualize:
            vis_path = vis_dir / f"{img_file.stem}_pred.png"
            visualize_predictions(str(img_file), filtered, str(vis_path), class_names)
    
    # Save predictions
    pred_file = output_dir / 'predictions.json'
    with open(pred_file, 'w') as f:
        json.dump(all_predictions, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"Inference completed!")
    print(f"{'='*80}")
    print(f"Total predictions: {len(all_predictions)}")
    print(f"Predictions saved to: {pred_file}")
    if args.visualize:
        print(f"Visualizations saved to: {vis_dir}")


if __name__ == '__main__':
    main()
