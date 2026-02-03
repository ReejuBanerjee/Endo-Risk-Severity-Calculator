import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import albumentations as A
import os
import numpy as np

# Import your scripts
from multi_task_model import MultiTaskDentalNet
from multi_task_loader import EndoDataset

# 1. SETUP - FORCE GPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Training on: {DEVICE}")

# 2. DEFINING DICE LOSS (The Magic Fix)
class DiceLoss(nn.Module):
    def __init__(self, smooth=1):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        # Flatten the tensors
        inputs = torch.sigmoid(inputs) # Convert to 0-1
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        # Calculate intersection
        intersection = (inputs * targets).sum()
        dice = (2.*intersection + self.smooth)/(inputs.sum() + targets.sum() + self.smooth)
        
        return 1 - dice # We want to minimize error, so 1 - dice

# 3. STRICT TRANSFORMS
transforms = A.Compose([
    A.Resize(256, 256),
    A.Rotate(limit=20, p=0.5),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
])

# 4. LOAD DATA
dataset = EndoDataset(root_dir="dataset", transform=transforms)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

# 5. NEW MODEL
model = MultiTaskDentalNet(num_classes=3).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Initialize the new loss functions
loss_fn_dice = DiceLoss()
loss_fn_class = nn.CrossEntropyLoss()

# 6. TRAINING LOOP
print("Starting 'Dice Loss' Training (The Nuclear Option)...")

for epoch in range(15): 
    total_loss = 0
    model.train()
    
    for images, masks, labels in loader:
        images, masks, labels = images.to(DEVICE), masks.to(DEVICE), labels.to(DEVICE)
        
        pred_masks, pred_labels = model(images)
        
        # Calculate Dice Loss (Shape matching)
        loss_seg = loss_fn_dice(pred_masks, masks)
        loss_cls = loss_fn_class(pred_labels, labels)
        
        # Total Loss
        loss = loss_seg + (0.5 * loss_cls)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1}/15. Loss: {avg_loss:.4f} (Lower is better!)")

# 7. SAVE
torch.save(model.state_dict(), "multitask_dental_model.pth")
print("\n✅ DONE! Saved 'multitask_dental_model.pth'")