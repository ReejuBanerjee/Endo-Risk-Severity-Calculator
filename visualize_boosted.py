import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import albumentations as A

# Import your scripts
from multi_task_model import MultiTaskDentalNet
from multi_task_loader import EndoDataset

# 1. SETUP
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Testing on: {DEVICE}")

model = MultiTaskDentalNet(num_classes=3).to(DEVICE)
model.load_state_dict(torch.load("multitask_dental_model.pth", map_location=torch.device(DEVICE)))
model.eval()

# 2. FIXED TRANSFORM (No Normalize, just Resize)
test_transform = A.Compose([
    A.Resize(256, 256),
])

dataset = EndoDataset(root_dir="dataset", transform=test_transform)
loader = DataLoader(dataset, batch_size=1, shuffle=True)

print("Searching for weak signals to boost...")

for i, (images, masks, labels) in enumerate(loader):
    images = images.to(DEVICE)
    
    with torch.no_grad():
        pred_masks, pred_labels = model(images)
    
    # --- THE SIGNAL BOOSTER ---
    # Get raw probabilities (e.g., 0.001, 0.002)
    heatmap = torch.sigmoid(pred_masks[0]).cpu().squeeze().numpy()
    
    # Find the range of the signal
    min_val = heatmap.min()
    max_val = heatmap.max()
    
    # Auto-Scale: Stretch the tiny difference to fill 0.0 to 1.0
    # If the model predicts 0.001 everywhere, but 0.002 at the cavity,
    # this math turns 0.002 into 1.0 (Red) and 0.001 into 0.0 (Blue).
    if max_val - min_val > 0:
        heatmap_boosted = (heatmap - min_val) / (max_val - min_val)
    else:
        heatmap_boosted = heatmap # Flat signal (rare)

    # PREPARE IMAGES
    img_disp = images[0].cpu().permute(1, 2, 0).numpy()
    
    # PLOT
    plt.figure(figsize=(12, 4))
    
    # 1. X-Ray
    plt.subplot(1, 3, 1)
    plt.imshow(img_disp)
    plt.title(f"Original X-Ray\n(Sample {i})")
    plt.axis('off')
    
    # 2. Boosted Heatmap
    plt.subplot(1, 3, 2)
    plt.imshow(heatmap_boosted, cmap='jet')
    plt.title("AI Attention (Signal Boosted)")
    plt.axis('off')
    
    # 3. Overlay
    plt.subplot(1, 3, 3)
    plt.imshow(img_disp)
    plt.imshow(heatmap_boosted, cmap='jet', alpha=0.5) 
    plt.title("Enhanced Detection")
    plt.axis('off')
    
    filename = f"boosted_result_{i}.png"
    plt.savefig(filename)
    plt.close()
    
    print(f"Saved {filename}")
    
    if i >= 5: break 

print("\n✅ Done. Check 'boosted_result_0.png'.")
print("You should see colored blobs now instead of a flat blue screen.")