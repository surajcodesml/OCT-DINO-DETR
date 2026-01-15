#!/usr/bin/env python3
"""
Threshold sweep tool for optimizing confidence thresholds.
Sweeps fovea and lesion thresholds on validation set to find optimal values.
"""

import argparse
import json
import os
import os.path as osp
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from mmengine.config import Config
from mmdet.apis import init_detector, inference_detector
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import sys
sys.path.append(str(Path(__file__).parent.parent / 'infer'))
from postprocess import postprocess_per_image


def evaluate_with_thresholds(model, img_dir, gt_json, t_fovea, t_lesion, device='cuda:0'):
    """Run inference and evaluation with given thresholds."""
    # Get image files
    img_files = sorted(list(Path(img_dir).glob('*.png')) + list(Path(img_dir).glob('*.jpg')))
    
    all_predictions = []
    
    for img_file in img_files:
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
                'category_id': int(label) + 1,
                'image_id': int(img_file.stem.split('_')[-1]) if '_' in img_file.stem else hash(img_file.stem) % 100000,
            })
        
        # Apply post-processing
        filtered = postprocess_per_image(predictions, t_fovea=t_fovea, t_lesion=t_lesion)
        all_predictions.extend(filtered)
    
    # Evaluate using COCO metrics
    coco_gt = COCO(gt_json)
    
    if len(all_predictions) == 0:
        return {'mAP': 0.0, 'mAP_50': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    
    coco_dt = coco_gt.loadRes(all_predictions)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    
    # Extract metrics
    metrics = {
        'mAP': coco_eval.stats[0],
        'mAP_50': coco_eval.stats[1],
        'mAP_75': coco_eval.stats[2],
        'precision': coco_eval.stats[0],  # Approximation
        'recall': coco_eval.stats[8],     # Approximation
    }
    
    # Compute F1
    if metrics['precision'] + metrics['recall'] > 0:
        metrics['f1'] = 2 * (metrics['precision'] * metrics['recall']) / (metrics['precision'] + metrics['recall'])
    else:
        metrics['f1'] = 0.0
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Sweep thresholds to find optimal values')
    parser.add_argument('--config', required=True, help='Config file')
    parser.add_argument('--checkpoint', required=True, help='Checkpoint file')
    parser.add_argument('--img_dir', required=True, help='Validation image directory')
    parser.add_argument('--gt_json', required=True, help='Ground truth JSON')
    parser.add_argument('--output_dir', required=True, help='Output directory')
    parser.add_argument('--fovea_range', nargs=3, type=float, default=[0.3, 0.7, 0.1],
                       help='Fovea threshold range: start, end, step')
    parser.add_argument('--lesion_range', nargs=3, type=float, default=[0.3, 0.7, 0.1],
                       help='Lesion threshold range: start, end, step')
    parser.add_argument('--device', default='cuda:0', help='Device to use')
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print(f"Loading model...")
    cfg = Config.fromfile(args.config)
    model = init_detector(cfg, args.checkpoint, device=args.device)
    
    # Generate threshold combinations
    fovea_thresholds = np.arange(args.fovea_range[0], args.fovea_range[1] + args.fovea_range[2]/2, args.fovea_range[2])
    lesion_thresholds = np.arange(args.lesion_range[0], args.lesion_range[1] + args.lesion_range[2]/2, args.lesion_range[2])
    
    print(f"\nSweeping thresholds...")
    print(f"  Fovea: {fovea_thresholds}")
    print(f"  Lesion: {lesion_thresholds}")
    print(f"  Total combinations: {len(fovea_thresholds) * len(lesion_thresholds)}")
    
    results = []
    best_f1 = 0.0
    best_thresholds = None
    
    total = len(fovea_thresholds) * len(lesion_thresholds)
    pbar = tqdm(total=total, desc="Sweeping")
    
    for t_fovea in fovea_thresholds:
        for t_lesion in lesion_thresholds:
            metrics = evaluate_with_thresholds(
                model, args.img_dir, args.gt_json,
                t_fovea, t_lesion, args.device
            )
            
            result = {
                't_fovea': float(t_fovea),
                't_lesion': float(t_lesion),
                **metrics
            }
            results.append(result)
            
            if metrics['f1'] > best_f1:
                best_f1 = metrics['f1']
                best_thresholds = (t_fovea, t_lesion)
            
            pbar.update(1)
            pbar.set_postfix({'best_f1': f"{best_f1:.4f}", 
                            'best_t': f"({best_thresholds[0]:.2f}, {best_thresholds[1]:.2f})"})
    
    pbar.close()
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv(output_dir / 'sweep_results.csv', index=False)
    
    # Save best thresholds
    best_result = {
        't_fovea': best_thresholds[0],
        't_lesion': best_thresholds[1],
        'f1': best_f1,
        'metrics': df[df['f1'] == best_f1].iloc[0].to_dict()
    }
    
    with open(output_dir / 'best_thresholds.json', 'w') as f:
        json.dump(best_result, f, indent=2)
    
    # Create heatmap
    pivot = df.pivot(index='t_fovea', columns='t_lesion', values='f1')
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='viridis')
    plt.title('F1 Score Heatmap')
    plt.xlabel('Lesion Threshold')
    plt.ylabel('Fovea Threshold')
    plt.tight_layout()
    plt.savefig(output_dir / 'f1_heatmap.png', dpi=150)
    plt.close()
    
    print(f"\n{'='*80}")
    print(f"Threshold sweep completed!")
    print(f"{'='*80}")
    print(f"Best thresholds:")
    print(f"  Fovea: {best_thresholds[0]:.2f}")
    print(f"  Lesion: {best_thresholds[1]:.2f}")
    print(f"  F1 Score: {best_f1:.4f}")
    print(f"\nResults saved to:")
    print(f"  CSV: {output_dir / 'sweep_results.csv'}")
    print(f"  Best: {output_dir / 'best_thresholds.json'}")
    print(f"  Heatmap: {output_dir / 'f1_heatmap.png'}")


if __name__ == '__main__':
    main()
