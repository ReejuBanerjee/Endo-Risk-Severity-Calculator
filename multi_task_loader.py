import os
import torch
import pandas as pd
import cv2
import numpy as np
from torch.utils.data import Dataset

class EndoDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # 1. Load the CSV you just created
        csv_path = os.path.join(root_dir, "metadata.csv")
        self.data = pd.read_csv(csv_path)
        
        # 2. Check if the 'mask_filename' column exists (This is the new column we added in fix_dataset.py)
        if 'mask_filename' not in self.data.columns:
            raise ValueError("Error: Your metadata.csv is old. Please run 'python fix_dataset.py' again.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 3. Read directly from the CSV (No guessing!)
        row = self.data.iloc[idx]
        
        img_name = row['filename']
        mask_name = row['mask_filename']  # This column tells us exactly which file to pick
        severity = row['severity']
        
        img_path = os.path.join(self.root_dir, "images", img_name)
        mask_path = os.path.join(self.root_dir, "masks", mask_name)
        
        # 4. Load Files
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # 5. Apply Augmentations
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            
        # 6. Convert to Tensor
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0).float() / 255.0
        
        return image, mask, torch.tensor(severity).long()