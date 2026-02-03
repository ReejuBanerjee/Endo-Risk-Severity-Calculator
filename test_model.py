import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import albumentations as A
import cv2

# Import your existing scripts
from multi_task_model import MultiTaskDentalNet
from multi_task_loader import EndoDataset

# 1. SETUP
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Testing on: {DEVICE}")

model = MultiTaskDentalNet(num_classes=3).to(DEVICE)
# Load the model
try:
    model.load_state_dict(torch.load("multitask_dental_model.pth", map_location=torch.device(DEVICE)))
    print("✅ Model loaded successfully.")
except:
    print("❌ Could not load model. Make sure 'multitask_dental_model.pth' exists.")
    exit()

model.eval()

# 2. FIXED TRANSFORM (Matches Training)
# We removed A.Normalize because your loader already divides by 255.
test_transform = A.Compose([
    A.Resize(256, 256),
])

dataset = EndoDataset(root_dir="dataset", transform=test_transform)
loader = DataLoader(dataset, batch_size=1, shuffle=True)

print("Searching for a good detection to visualize...")

best_dice = -1
saved_fig = False

# Check 20 images
for i, (images, masks, labels) in enumerate(loader):
    images, masks = images.to(DEVICE), masks.to(DEVICE)
    
    with torch.no_grad():
        pred_masks, pred_labels = model(images)
        
    # Get Heatmap
    heatmap = torch.sigmoid(pred_masks[0]).cpu().squeeze().numpy()
    
    # Calculate Dice
    pred_binary = (heatmap > 0.1).astype(np.float32) # Low threshold
    true_mask = masks[0].cpu().squeeze().numpy()
    
    intersection = (pred_binary * true_mask).sum()
    dice = (2. * intersection) / (pred_binary.sum() + true_mask.sum() + 1e-6)
    
    # Logic: Save if it found anything or if it's the best so far
    found_something = pred_binary.sum() > 10
    
    if found_something and dice >= best_dice:
        best_dice = dice
        
        # PREPARE DISPLAY
        # Simple convert from Tensor (0-1) to Numpy (0-1)
        img_disp = images[0].cpu().permute(1, 2, 0).numpy()
        
        plt.figure(figsize=(12, 4))
        
        # 1. Original
        plt.subplot(1, 3, 1)
        plt.imshow(img_disp)
        plt.title(f"X-Ray (Actual Image)\nTrue Severity: {labels[0].item()}")
        plt.axis('off')
        
        # 2. AI Heatmap
        plt.subplot(1, 3, 2)
        plt.imshow(heatmap, cmap='jet', vmin=0, vmax=1)
        plt.title("AI Attention Map")
        plt.axis('off')
        
        # 3. Overlay
        plt.subplot(1, 3, 3)
        plt.imshow(img_disp)
        plt.imshow(heatmap, cmap='jet', alpha=0.5, vmin=0, vmax=1)
        plt.title(f"Prediction Overlay\nDice Score: {dice:.4f}")
        plt.axis('off')
        
        plt.savefig("final_result.png")
        plt.close()
        saved_fig = True
        print(f"Found candidate (Dice: {dice:.4f}). Saved to final_result.png")

    if i > 20: break

if saved_fig:
    print("\n✅ DONE! Open 'final_result.png'. You should see a REAL X-ray now!")
else:
    print("\n⚠️ Still shy. Try running continue_training.py on GPU for better results.")