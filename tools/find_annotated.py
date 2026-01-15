#!/usr/bin/env python3
"""
Find samples with actual annotations (fovea and lesions).
"""

import pickle
import torch
from pathlib import Path
from collections import Counter

def find_annotated_samples(pkl_dir, max_search=1000):
    """Find samples with fovea (label=0) and lesion (label=1) annotations."""
    pkl_dir = Path(pkl_dir)
    pkl_files = sorted(pkl_dir.glob("*.pkl"))
    
    fovea_samples = []
    lesion_samples = []
    no_object_samples = []
    
    print(f"Searching through {min(max_search, len(pkl_files))} samples...")
    
    for i, pkl_path in enumerate(pkl_files[:max_search]):
        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1} samples...")
        
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        
        labels = data.get('label', data.get('labels', None))
        if labels is not None:
            if hasattr(labels, 'numpy'):
                labels = labels.cpu().numpy() if hasattr(labels, 'cpu') else labels.numpy()
            
            if 0 in labels:
                fovea_samples.append(pkl_path.name)
            if 1 in labels:
                lesion_samples.append(pkl_path.name)
            if 2 in labels and len(labels) == 1:
                no_object_samples.append(pkl_path.name)
    
    print(f"\n{'='*80}")
    print("Results:")
    print(f"{'='*80}")
    print(f"Samples with fovea (label=0): {len(fovea_samples)}")
    print(f"  Examples: {fovea_samples[:5]}")
    print(f"\nSamples with lesion (label=1): {len(lesion_samples)}")
    print(f"  Examples: {lesion_samples[:5]}")
    print(f"\nSamples with only no-object (label=2): {len(no_object_samples)}")
    print(f"  Examples: {no_object_samples[:5]}")
    
    return fovea_samples, lesion_samples, no_object_samples

if __name__ == "__main__":
    pkl_dir = Path("/home/suraj/Data/Nemours/pickle")
    fovea_samples, lesion_samples, no_object_samples = find_annotated_samples(pkl_dir, max_search=1000)
    
    # Inspect a fovea sample if found
    if fovea_samples:
        print(f"\n{'='*80}")
        print(f"Inspecting fovea sample: {fovea_samples[0]}")
        print(f"{'='*80}")
        with open(pkl_dir / fovea_samples[0], 'rb') as f:
            data = pickle.load(f)
        for k, v in data.items():
            if hasattr(v, 'shape'):
                print(f"{k}: shape={v.shape}, dtype={v.dtype}")
                if k in ['label', 'labels', 'box', 'bbox', 'bboxes']:
                    val = v.cpu().numpy() if hasattr(v, 'cpu') else v.numpy() if hasattr(v, 'numpy') else v
                    print(f"  Values: {val}")
            else:
                print(f"{k}: {v}")
    
    # Inspect a lesion sample if found
    if lesion_samples:
        print(f"\n{'='*80}")
        print(f"Inspecting lesion sample: {lesion_samples[0]}")
        print(f"{'='*80}")
        with open(pkl_dir / lesion_samples[0], 'rb') as f:
            data = pickle.load(f)
        for k, v in data.items():
            if hasattr(v, 'shape'):
                print(f"{k}: shape={v.shape}, dtype={v.dtype}")
                if k in ['label', 'labels', 'box', 'bbox', 'bboxes']:
                    val = v.cpu().numpy() if hasattr(v, 'cpu') else v.numpy() if hasattr(v, 'numpy') else v
                    print(f"  Values: {val}")
            else:
                print(f"{k}: {v}")
