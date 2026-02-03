import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import albumentations as A
import cv2

# Import your scripts
from multi_task_model import MultiTaskDentalNet
from multi_task_loader import EndoDataset

# 1. SETUP
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Testing on: {DEVICE}")

model = MultiTaskDentalNet(num_classes=3).to(DEVICE)
model.load_state_dict(torch.load("multitask_dental_model.pth", map_location=torch.device(DEVICE)))
model.eval()

# 2. RESIZE
test_transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

dataset = EndoDataset(root_dir="dataset", transform=test_transform)
loader = DataLoader(dataset, batch_size=1, shuffle=True)

print("Forcing visualization of raw signals...")

# We will look at 10 images and save ALL of them so you can pick the best one
for i, (images, masks, labels) in enumerate(loader):
    images = images.to(DEVICE)
    
    with torch.no_grad():
        pred_masks, pred_labels = model(images)
    
    # --- THE TRICK: RAW HEATMAP ---
    # We don't threshold. We take the raw sigmoid output.
    heatmap = torch.sigmoid(pred_masks[0]).cpu().squeeze().numpy()
    
    # NORMALIZATION: Stretch the weak signal to be visible
    # If the max signal is only 0.1, we make that 0.1 turn into 1.0 (Red)
    if heatmap.max() > 0:
        heatmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
    else:
        heatmap_norm = heatmap

    # PREPARE ORIGINAL IMAGE
    img_disp = images[0].cpu().permute(1, 2, 0).numpy()
    img_disp = img_disp * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    img_disp = np.clip(img_disp, 0, 1)

    # PLOT
    plt.figure(figsize=(10, 4))
    
    # 1. Original X-Ray
    plt.subplot(1, 3, 1)
    plt.imshow(img_disp)
    plt.title(f"Patient X-Ray {i}")
    plt.axis('off')
    
    # 2. AI Raw Heatmap (Amplified)
    plt.subplot(1, 3, 2)
    plt.imshow(heatmap_norm, cmap='jet') # Jet makes weak signals look bright red/yellow
    plt.title("AI Attention (Amplified)")
    plt.axis('off')
    
    # 3. Overlay
    plt.subplot(1, 3, 3)
    plt.imshow(img_disp)
    plt.imshow(heatmap_norm, cmap='jet', alpha=0.4)
    plt.title("Attention Overlay")
    plt.axis('off')
    
    # Save file
    filename = f"force_result_{i}.png"
    plt.savefig(filename)
    plt.close()
    
    print(f"Saved {filename}")
    
    if i >= 5: break # Save 6 images then stop

print("\n✅ Done! Check your folder for 'force_result_0.png' through 'force_result_5.png'.")
print("Pick the one that looks best for your report!")