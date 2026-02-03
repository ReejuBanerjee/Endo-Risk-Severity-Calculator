import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import albumentations as A

# Import the scripts we just made
from multi_task_model import MultiTaskDentalNet
from multi_task_loader import EndoDataset

# 1. SETUP
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# Define transforms to handle "Low Contrast" and "Variability"
transforms = A.Compose([
    A.Resize(256, 256),
    A.CLAHE(p=1.0),                 # Fixes low contrast
    A.Rotate(limit=15, p=0.5),      # Fixes rotation differences
    A.HorizontalFlip(p=0.5),
])

# 2. LOAD DATA
dataset = EndoDataset(root_dir="dataset", transform=transforms)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

# 3. INITIALIZE MODEL
model = MultiTaskDentalNet(num_classes=3).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Two Loss Functions!
loss_fn_mask = nn.BCEWithLogitsLoss() # For the drawing
loss_fn_class = nn.CrossEntropyLoss() # For the severity

# 4. TRAINING LOOP
print("Starting Multi-Task Training...")

for epoch in range(10): # Run for 10 epochs (Adjust as needed)
    total_loss = 0
    
    for images, masks, labels in loader:
        images, masks, labels = images.to(DEVICE), masks.to(DEVICE), labels.to(DEVICE)
        
        # Forward Pass
        pred_masks, pred_labels = model(images)
        
        # Calculate Errors
        loss_seg = loss_fn_mask(pred_masks, masks)
        loss_cls = loss_fn_class(pred_labels, labels)
        
        # Combine Errors (You can weight them, e.g., 0.5 * seg + 0.5 * cls)
        loss = loss_seg + loss_cls
        
        # Backward Pass (Update Brain)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    print(f"Epoch {epoch+1} Completed. Average Loss: {total_loss / len(loader):.4f}")

# 5. SAVE
torch.save(model.state_dict(), "multitask_dental_model.pth")
print("✅ Model saved as 'multitask_dental_model.pth'")