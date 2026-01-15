#!/usr/bin/env python3
"""
Post-processing for DINO-DETR predictions with inference-time constraints.
Enforces: ≤1 fovea (top-1 by score), ≤2 lesions (top-2 by score)
"""

import numpy as np
from typing import List, Dict


def apply_constraints(predictions: List[Dict], 
                     t_fovea: float = 0.5,
                     t_lesion: float = 0.5,
                     fovea_id: int = 1,
                     lesion_id: int = 2) -> List[Dict]:
    """
    Apply inference-time constraints to predictions.
    
    Args:
        predictions: List of prediction dicts with keys:
            - bbox: [x, y, w, h]
            - score: confidence score
            - category_id: class ID
        t_fovea: Confidence threshold for fovea
        t_lesion: Confidence threshold for lesion
        fovea_id: Category ID for fovea (default: 1)
        lesion_id: Category ID for lesion (default: 2)
    
    Returns:
        Filtered predictions satisfying constraints
    """
    # Separate by class
    fovea_preds = [p for p in predictions if p['category_id'] == fovea_id]
    lesion_preds = [p for p in predictions if p['category_id'] == lesion_id]
    
    # Apply thresholds
    fovea_preds = [p for p in fovea_preds if p['score'] >= t_fovea]
    lesion_preds = [p for p in lesion_preds if p['score'] >= t_lesion]
    
    # Sort by score (descending)
    fovea_preds.sort(key=lambda x: x['score'], reverse=True)
    lesion_preds.sort(key=lambda x: x['score'], reverse=True)
    
    # Apply top-k constraints
    fovea_preds = fovea_preds[:1]   # Top-1 fovea
    lesion_preds = lesion_preds[:2]  # Top-2 lesions
    
    # Combine and return
    return fovea_preds + lesion_preds


def apply_nms(predictions: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
    """
    Apply Non-Maximum Suppression to predictions.
    
    Args:
        predictions: List of prediction dicts
        iou_threshold: IoU threshold for NMS
    
    Returns:
        Predictions after NMS
    """
    if len(predictions) == 0:
        return []
    
    # Sort by score
    predictions = sorted(predictions, key=lambda x: x['score'], reverse=True)
    
    keep = []
    while len(predictions) > 0:
        # Keep highest scoring box
        keep.append(predictions[0])
        predictions = predictions[1:]
        
        if len(predictions) == 0:
            break
        
        # Compute IoU with remaining boxes
        kept_box = keep[-1]['bbox']
        ious = [compute_iou(kept_box, p['bbox']) for p in predictions]
        
        # Remove boxes with high IoU
        predictions = [p for p, iou in zip(predictions, ious) if iou < iou_threshold]
    
    return keep


def compute_iou(box1, box2):
    """
    Compute IoU between two boxes in [x, y, w, h] format.
    
    Args:
        box1: [x, y, w, h]
        box2: [x, y, w, h]
    
    Returns:
        IoU score
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Convert to [x1, y1, x2, y2]
    box1_x1, box1_y1 = x1, y1
    box1_x2, box1_y2 = x1 + w1, y1 + h1
    box2_x1, box2_y1 = x2, y2
    box2_x2, box2_y2 = x2 + w2, y2 + h2
    
    # Compute intersection
    inter_x1 = max(box1_x1, box2_x1)
    inter_y1 = max(box1_y1, box2_y1)
    inter_x2 = min(box1_x2, box2_x2)
    inter_y2 = min(box1_y2, box2_y2)
    
    if inter_x2 < inter_x1 or inter_y2 < inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    
    # Compute union
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def postprocess_per_image(predictions: List[Dict],
                          t_fovea: float = 0.5,
                          t_lesion: float = 0.5,
                          use_nms: bool = False,
                          nms_iou: float = 0.5) -> List[Dict]:
    """
    Full post-processing pipeline for a single image.
    
    Args:
        predictions: Raw predictions for one image
        t_fovea: Fovea confidence threshold
        t_lesion: Lesion confidence threshold
        use_nms: Whether to apply NMS before constraints
        nms_iou: IoU threshold for NMS
    
    Returns:
        Post-processed predictions
    """
    if len(predictions) == 0:
        return []
    
    # Optional: Apply NMS first
    if use_nms:
        # Apply NMS per class
        fovea_preds = [p for p in predictions if p['category_id'] == 1]
        lesion_preds = [p for p in predictions if p['category_id'] == 2]
        
        fovea_preds = apply_nms(fovea_preds, nms_iou)
        lesion_preds = apply_nms(lesion_preds, nms_iou)
        
        predictions = fovea_preds + lesion_preds
    
    # Apply constraints
    filtered = apply_constraints(predictions, t_fovea, t_lesion)
    
    return filtered
