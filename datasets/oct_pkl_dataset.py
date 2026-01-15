#!/usr/bin/env python3
"""
OCT Pickle Dataset for DINO-DETR training.

Loads OCT B-scan images from pickle files with bounding box annotations.
Filters out label=2 (no-object) and validates fovea constraint (≤1 per image).
"""

import pickle
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from torch.utils.data import Dataset


class OCTPklDataset(Dataset):
    """
    Dataset for loading OCT B-scan images from pickle files.
    
    Each pickle file contains:
        - img: torch.Tensor of shape (3, H, W), normalized [0, 1]
        - box: torch.Tensor of shape (N, 4), normalized coords [x1, y1, x2, y2]
        - label: torch.Tensor of shape (N,), values in {0, 1, 2}
        - name: str, image identifier
    
    Args:
        pkl_dir: Directory containing .pkl files
        img_size: (width, height) of images for bbox conversion
        filter_no_object: If True, filter out label=2 annotations
        validate_fovea: If True, assert ≤1 fovea per sample
    """
    
    def __init__(
        self,
        pkl_dir: str,
        img_size: Tuple[int, int] = (576, 256),  # (W, H)
        filter_no_object: bool = True,
        validate_fovea: bool = True,
    ):
        self.pkl_dir = Path(pkl_dir)
        self.img_width, self.img_height = img_size
        self.filter_no_object = filter_no_object
        self.validate_fovea = validate_fovea
        
        # Load all pickle files
        self.pkl_files = sorted(self.pkl_dir.glob("*.pkl"))
        if len(self.pkl_files) == 0:
            raise ValueError(f"No .pkl files found in {pkl_dir}")
        
        print(f"Loaded {len(self.pkl_files)} pickle files from {pkl_dir}")
    
    def __len__(self) -> int:
        return len(self.pkl_files)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Load and process a single sample.
        
        Returns:
            dict with keys:
                - image: torch.Tensor (3, H, W), float32, [0, 1]
                - bboxes: np.ndarray (N, 4), float32, pixel coords [x1, y1, x2, y2]
                - labels: np.ndarray (N,), int64, values in {0, 1}
                - image_id: str
        """
        pkl_path = self.pkl_files[idx]
        
        # Load pickle file
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        
        # Extract data
        img = data['img']  # torch.Tensor (3, H, W)
        boxes = data['box']  # torch.Tensor (N, 4), normalized [x1, y1, x2, y2]
        labels = data['label']  # torch.Tensor (N,)
        name = data['name']  # str
        
        # Convert to numpy
        if hasattr(boxes, 'numpy'):
            boxes = boxes.cpu().numpy() if hasattr(boxes, 'cpu') else boxes.numpy()
        if hasattr(labels, 'numpy'):
            labels = labels.cpu().numpy() if hasattr(labels, 'cpu') else labels.numpy()
        
        # Filter out label=2 (no-object) if requested
        if self.filter_no_object:
            valid_mask = labels != 2
            boxes = boxes[valid_mask]
            labels = labels[valid_mask]
        
        # Handle fovea constraint: ≤1 fovea box per sample
        # If multiple fovea boxes exist, keep only the first one and log warning
        if self.validate_fovea:
            fovea_mask = labels == 0
            num_fovea = np.sum(fovea_mask)
            if num_fovea > 1:
                print(f"WARNING: Sample {name} has {num_fovea} fovea boxes. Keeping only the first one.")
                # Find indices of fovea boxes
                fovea_indices = np.where(fovea_mask)[0]
                # Keep only the first fovea box, remove the rest
                keep_mask = np.ones(len(labels), dtype=bool)
                keep_mask[fovea_indices[1:]] = False
                boxes = boxes[keep_mask]
                labels = labels[keep_mask]
        
        # Convert bboxes from [cx, cy, w, h] normalized to [x1, y1, x2, y2] pixel coordinates
        # Input format: [x_center, y_center, width, height] in normalized coords [0, 1]
        # Output format: [x1, y1, x2, y2] in pixel coordinates
        boxes_pixel = np.zeros_like(boxes, dtype=np.float32)
        
        if len(boxes) > 0:
            cx = boxes[:, 0] * self.img_width   # center x in pixels
            cy = boxes[:, 1] * self.img_height  # center y in pixels
            w = boxes[:, 2] * self.img_width    # width in pixels
            h = boxes[:, 3] * self.img_height   # height in pixels
            
            # Convert to corner format
            boxes_pixel[:, 0] = cx - w / 2  # x1
            boxes_pixel[:, 1] = cy - h / 2  # y1
            boxes_pixel[:, 2] = cx + w / 2  # x2
            boxes_pixel[:, 3] = cy + h / 2  # y2
            
            # Clip to image boundaries
            boxes_pixel[:, 0] = np.clip(boxes_pixel[:, 0], 0, self.img_width)
            boxes_pixel[:, 1] = np.clip(boxes_pixel[:, 1], 0, self.img_height)
            boxes_pixel[:, 2] = np.clip(boxes_pixel[:, 2], 0, self.img_width)
            boxes_pixel[:, 3] = np.clip(boxes_pixel[:, 3], 0, self.img_height)
        
        # Ensure image is float32 tensor
        if not isinstance(img, torch.Tensor):
            img = torch.from_numpy(img)
        img = img.float()
        
        return {
            'image': img,
            'bboxes': boxes_pixel,
            'labels': labels.astype(np.int64),
            'image_id': name,
        }
    
    def get_patient_id(self, filename: str) -> str:
        """
        Extract patient ID from filename.
        
        Filename format: {patient_id}_{bscan_index}.pkl
        Example: '3_L_4017.pkl' -> patient_id='3_L_4', bscan_index='017'
        
        Args:
            filename: Pickle filename (with or without .pkl extension)
        
        Returns:
            patient_id: Patient identifier
        """
        # Remove .pkl extension if present
        name = filename.replace('.pkl', '')
        
        # Last 3 digits are bscan index, everything before is patient ID
        if len(name) >= 3:
            patient_id = name[:-3]  # Everything except last 3 chars
        else:
            # Fallback for edge cases
            patient_id = name
        
        return patient_id
    
    def get_patient_split(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ) -> Tuple[List[int], List[int], List[int]]:
        """
        Split dataset by patient ID to avoid data leakage.
        
        Args:
            train_ratio: Fraction of patients for training
            val_ratio: Fraction of patients for validation
            test_ratio: Fraction of patients for testing
            seed: Random seed for reproducibility
        
        Returns:
            train_indices, val_indices, test_indices
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Split ratios must sum to 1.0"
        
        # Group samples by patient ID
        patient_to_indices = {}
        for idx, pkl_file in enumerate(self.pkl_files):
            patient_id = self.get_patient_id(pkl_file.name)
            if patient_id not in patient_to_indices:
                patient_to_indices[patient_id] = []
            patient_to_indices[patient_id].append(idx)
        
        # Get unique patient IDs and shuffle
        patient_ids = sorted(patient_to_indices.keys())
        np.random.seed(seed)
        np.random.shuffle(patient_ids)
        
        # Split patients
        n_patients = len(patient_ids)
        n_train = int(n_patients * train_ratio)
        n_val = int(n_patients * val_ratio)
        
        train_patients = patient_ids[:n_train]
        val_patients = patient_ids[n_train:n_train + n_val]
        test_patients = patient_ids[n_train + n_val:]
        
        # Collect indices for each split
        train_indices = []
        val_indices = []
        test_indices = []
        
        for patient_id in train_patients:
            train_indices.extend(patient_to_indices[patient_id])
        for patient_id in val_patients:
            val_indices.extend(patient_to_indices[patient_id])
        for patient_id in test_patients:
            test_indices.extend(patient_to_indices[patient_id])
        
        print(f"\nPatient-based split:")
        print(f"  Train: {len(train_patients)} patients, {len(train_indices)} samples")
        print(f"  Val:   {len(val_patients)} patients, {len(val_indices)} samples")
        print(f"  Test:  {len(test_patients)} patients, {len(test_indices)} samples")
        
        return train_indices, val_indices, test_indices


if __name__ == "__main__":
    # Test dataset loading
    dataset = OCTPklDataset("/home/suraj/Data/Nemours/pickle")
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Test loading a sample
    sample = dataset[0]
    print(f"\nSample 0:")
    print(f"  Image shape: {sample['image'].shape}")
    print(f"  Bboxes shape: {sample['bboxes'].shape}")
    print(f"  Labels: {sample['labels']}")
    print(f"  Image ID: {sample['image_id']}")
    
    # Test patient split
    train_idx, val_idx, test_idx = dataset.get_patient_split()
    print(f"\nSplit sizes: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
