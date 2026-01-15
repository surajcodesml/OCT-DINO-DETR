#!/usr/bin/env python3
"""
Inspect pickle files to understand data structure.
Usage: python tools/inspect_pkl.py
"""

import pickle
import numpy as np
from pathlib import Path
from collections import Counter
import torch  # Required for loading torch-saved pickle files

def inspect_single_file(pkl_path):
    """Inspect a single pickle file and print its structure."""
    print(f"\n{'='*80}")
    print(f"Inspecting: {pkl_path.name}")
    print(f"{'='*80}")
    
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"\nData type: {type(data)}")
    
    if isinstance(data, dict):
        print(f"\nKeys: {list(data.keys())}")
        for key, value in data.items():
            # Convert torch tensors to numpy for easier inspection
            if hasattr(value, 'numpy'):
                value_np = value.cpu().numpy() if hasattr(value, 'cpu') else value.numpy()
                print(f"\n{key}:")
                print(f"  - Type: {type(value)} (torch.Tensor)")
                print(f"  - Shape: {value.shape}")
                print(f"  - Dtype: {value.dtype}")
                if value_np.size > 0:
                    print(f"  - Min: {value_np.min()}, Max: {value_np.max()}")
                if value_np.size < 20:
                    print(f"  - Values:\n{value_np}")
            elif isinstance(value, np.ndarray):
                print(f"\n{key}:")
                print(f"  - Type: {type(value)}")
                print(f"  - Shape: {value.shape}")
                print(f"  - Dtype: {value.dtype}")
                if value.size > 0:
                    print(f"  - Min: {value.min()}, Max: {value.max()}")
                if value.size < 20:
                    print(f"  - Values:\n{value}")
            else:
                print(f"\n{key}: {type(value)}")
                if not isinstance(value, (list, dict)) or len(str(value)) < 200:
                    print(f"  - Value: {value}")
    else:
        print(f"Unexpected data structure: {type(data)}")
    
    return data

def analyze_dataset(pkl_dir, num_samples=10):
    """Analyze multiple pickle files to understand dataset statistics."""
    pkl_dir = Path(pkl_dir)
    pkl_files = sorted(pkl_dir.glob("*.pkl"))
    
    print(f"\n{'='*80}")
    print(f"Dataset Analysis")
    print(f"{'='*80}")
    print(f"Total pickle files: {len(pkl_files)}")
    
    # Collect statistics
    label_counts = Counter()
    bbox_counts = []
    fovea_counts = []
    lesion_counts = []
    no_object_counts = []
    samples_with_multiple_foveas = []
    img_shapes = []
    
    for i, pkl_path in enumerate(pkl_files[:num_samples]):
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        
        # Extract data
        if isinstance(data, dict):
            # Get labels - handle both 'label' and 'labels' keys
            labels = data.get('labels', data.get('label', None))
            bboxes = data.get('bboxes', data.get('bbox', data.get('box', None)))
            img = data.get('img', data.get('image', None))
            
            # Convert torch tensors to numpy
            if labels is not None and hasattr(labels, 'numpy'):
                labels = labels.cpu().numpy() if hasattr(labels, 'cpu') else labels.numpy()
            if bboxes is not None and hasattr(bboxes, 'numpy'):
                bboxes = bboxes.cpu().numpy() if hasattr(bboxes, 'cpu') else bboxes.numpy()
            if img is not None and hasattr(img, 'shape'):
                img_shapes.append(img.shape)
            
            if labels is not None:
                if isinstance(labels, np.ndarray):
                    label_counts.update(labels.tolist())
                    bbox_counts.append(len(labels))
                    
                    # Count per class
                    fovea_count = np.sum(labels == 0)
                    lesion_count = np.sum(labels == 1)
                    no_obj_count = np.sum(labels == 2)
                    
                    fovea_counts.append(fovea_count)
                    lesion_counts.append(lesion_count)
                    no_object_counts.append(no_obj_count)
                    
                    if fovea_count > 1:
                        samples_with_multiple_foveas.append(pkl_path.name)
    
    print(f"\n--- Label Distribution (first {num_samples} samples) ---")
    print(f"Label counts: {dict(label_counts)}")
    print(f"  - Class 0 (fovea): {label_counts.get(0, 0)}")
    print(f"  - Class 1 (lesion): {label_counts.get(1, 0)}")
    print(f"  - Class 2 (no-object): {label_counts.get(2, 0)}")
    
    if bbox_counts:
        print(f"\n--- Bounding Box Statistics ---")
        print(f"Total boxes per sample: min={min(bbox_counts)}, max={max(bbox_counts)}, mean={np.mean(bbox_counts):.2f}")
        print(f"Fovea boxes per sample: min={min(fovea_counts)}, max={max(fovea_counts)}, mean={np.mean(fovea_counts):.2f}")
        print(f"Lesion boxes per sample: min={min(lesion_counts)}, max={max(lesion_counts)}, mean={np.mean(lesion_counts):.2f}")
        print(f"No-object boxes per sample: min={min(no_object_counts)}, max={max(no_object_counts)}, mean={np.mean(no_object_counts):.2f}")
    
    if img_shapes:
        print(f"\n--- Image Statistics ---")
        unique_shapes = list(set([tuple(s) for s in img_shapes]))
        print(f"Image shapes found: {unique_shapes}")
    
    if samples_with_multiple_foveas:
        print(f"\n⚠️  WARNING: {len(samples_with_multiple_foveas)} samples have multiple fovea boxes!")
        print(f"Examples: {samples_with_multiple_foveas[:5]}")
    
    return {
        'label_counts': label_counts,
        'bbox_counts': bbox_counts,
        'fovea_counts': fovea_counts,
        'lesion_counts': lesion_counts,
        'samples_with_multiple_foveas': samples_with_multiple_foveas,
        'img_shapes': img_shapes
    }

def main():
    pkl_dir = Path("/home/suraj/Data/Nemours/pickle")
    
    # Inspect first file in detail
    pkl_files = sorted(pkl_dir.glob("*.pkl"))
    if pkl_files:
        inspect_single_file(pkl_files[0])
        
        # Inspect a few more examples
        print(f"\n\n{'#'*80}")
        print("Inspecting additional samples...")
        print(f"{'#'*80}")
        
        for pkl_path in pkl_files[1:3]:
            inspect_single_file(pkl_path)
    
    # Analyze dataset statistics
    print(f"\n\n{'#'*80}")
    print("Dataset-wide analysis...")
    print(f"{'#'*80}")
    stats = analyze_dataset(pkl_dir, num_samples=100)
    
    print("\n✓ Inspection complete!")

if __name__ == "__main__":
    main()
