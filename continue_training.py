import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import albumentations as A
import os

# Import your existing scripts
from multi_task_model import MultiTaskDentalNet
from multi_task_loader import EndoDataset

# 1. SETUP
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Resuming training on: {DEVICE}")

# Define transforms
transforms = A.Compose([
    A.Resize(256, 256),
    A.CLAHE(p=1.0),
    A.Rotate(limit=15, p=0.5),
    A.HorizontalFlip(p=0.5),
])

# 2. LOAD DATA
dataset = EndoDataset(root_dir="dataset", transform=transforms)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

# 3. LOAD THE EXISTING MODEL
model = MultiTaskDentalNet(num_classes=3).to(DEVICE)
if os.path.exists("multitask_dental_model.pth"):
    print("✅ Loading existing brain (continuing from Epoch 10)...")
    model.load_state_dict(torch.load("multitask_dental_model.pth", map_location=torch.device(DEVICE)))
else:
    print("⚠️ No saved model found. Starting from scratch.")

optimizer = optim.Adam(model.parameters(), lr=0.0001)

# 4. THE MAGIC FIX: WEIGHTED LOSS
# We tell the loss function that Positive pixels (cavities) are 10x more important
pos_weight = torch.tensor([10.0]).to(DEVICE) 
loss_fn_mask = nn.BCEWithLogitsLoss(pos_weight=pos_weight) 

loss_fn_class = nn.CrossEntropyLoss()

# 5. TRAINING LOOP (Train for 10 MORE epochs)
print("Starting 'Strict Teacher' Training (10 more epochs)...")

for epoch in range(10): 
    total_loss = 0
    model.train()
    
    for images, masks, labels in loader:
        images, masks, labels = images.to(DEVICE), masks.to(DEVICE), labels.to(DEVICE)
        
        # Forward Pass
        pred_masks, pred_labels = model(images)
        
        # Calculate Errors (With the new strict rules)
        loss_seg = loss_fn_mask(pred_masks, masks)
        loss_cls = loss_fn_class(pred_labels, labels)
        
        # We prioritize Segmentation now to fix the 0.00 score
        loss = (loss_seg * 2.0) + loss_cls 
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+11} Completed. Average Loss: {avg_loss:.4f}")

# 6. SAVE UPDATE
torch.save(model.state_dict(), "multitask_dental_model.pth")
print("✅ Updated model saved as 'multitask_dental_model.pth'")