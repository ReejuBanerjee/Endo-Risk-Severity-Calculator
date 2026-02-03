import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import albumentations as A
import os

# Import your scripts
from multi_task_model import MultiTaskDentalNet
from multi_task_loader import EndoDataset

# 1. SETUP - FORCE GPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Training on: {DEVICE}")

if DEVICE == "cpu":
    print("⚠️ WARNING: You are on CPU. This will be slow!")

# 2. STRICT TRANSFORMS (Data Augmentation)
transforms = A.Compose([
    A.Resize(256, 256),
    A.Rotate(limit=15, p=0.5),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2), # Add this to make it robust
])

# 3. LOAD DATA
dataset = EndoDataset(root_dir="dataset", transform=transforms)
loader = DataLoader(dataset, batch_size=8, shuffle=True) # Increased batch size for GPU

# 4. NEW MODEL (Fresh Start)
model = MultiTaskDentalNet(num_classes=3).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# 5. THE STRICT TEACHER (Weighted Loss)
# This is the secret. We tell it that finding a cavity is 20x more important!
pos_weight = torch.tensor([20.0]).to(DEVICE)
loss_fn_mask = nn.BCEWithLogitsLoss(pos_weight=pos_weight) 
loss_fn_class = nn.CrossEntropyLoss()

# 6. TRAINING LOOP
print("Starting Fresh GPU Training...")

for epoch in range(15): # Run for 15 epochs
    total_loss = 0
    model.train()
    
    for images, masks, labels in loader:
        images, masks, labels = images.to(DEVICE), masks.to(DEVICE), labels.to(DEVICE)
        
        # Forward Pass
        pred_masks, pred_labels = model(images)
        
        # Calculate Loss
        loss_seg = loss_fn_mask(pred_masks, masks)
        loss_cls = loss_fn_class(pred_labels, labels)
        
        # Prioritize Segmentation heavily
        loss = (loss_seg * 5.0) + loss_cls 
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1}/15 Completed. Loss: {avg_loss:.4f}")

# 7. SAVE
torch.save(model.state_dict(), "multitask_dental_model.pth")
print("\n✅ DONE! Saved new smart model to 'multitask_dental_model.pth'")