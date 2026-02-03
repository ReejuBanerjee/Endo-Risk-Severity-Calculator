import torch
import cv2
import numpy as np
import os
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from scipy.spatial.distance import cdist
import random

# --- CONFIGURATION ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL_PATH = "dental_model.pth"
IMAGE_DIR = "./dataset/images"
OUTPUT_DIR = "./results_gallery"
MAX_IMAGES = 20  # Force it to do 20 images

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- LOAD MODEL ---
print(f"DEBUG: Loading model on {DEVICE}...")
model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=1, classes=1)
model.to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# --- HELPER FUNCTIONS ---
def calculate_endo_risk(image, mask):
    h, w = image.shape
    caries_coords = np.argwhere(mask > 0.5)
    
    # If mask is empty, it's healthy
    if len(caries_coords) == 0:
        return "Healthy", "None", 0, np.zeros_like(image)

    # Heuristic: Find Pulp
    center_crop = image[:, int(w*0.35):int(w*0.65)] 
    threshold = np.percentile(center_crop, 5) 
    pulp_mask = np.zeros_like(image)
    pulp_indices = np.where(center_crop < threshold)
    pulp_mask[pulp_indices[0], pulp_indices[1] + int(w*0.35)] = 1
    
    pulp_coords = np.argwhere(pulp_mask > 0)
    if len(pulp_coords) == 0: return "Caries Detected", "Unknown", 0, pulp_mask

    # Distance Calc
    if len(caries_coords) > 500: caries_coords = caries_coords[::5] 
    if len(pulp_coords) > 500: pulp_coords = pulp_coords[::5]
    min_dist = np.min(cdist(caries_coords, pulp_coords))
    
    if min_dist < 15: risk = "CRITICAL (Root Canal)"
    elif min_dist < 40: risk = "MODERATE (Deep Filling)"
    else: risk = "LOW (Simple Filling)"
        
    return "Caries Pos", risk, min_dist, pulp_mask

def process_single_image(filepath, filename, index):
    print(f"[{index}] Processing: {filename}...")
    original = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    if original is None: return
    
    original_resized = cv2.resize(original, (256, 256))
    input_tensor = torch.tensor(original_resized/255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred_mask = model(input_tensor)
        pred_mask = (pred_mask > 0.5).float().cpu().numpy()[0,0]

    diagnosis, risk, dist, pulp_vis = calculate_endo_risk(original_resized, pred_mask)

    # Only save if it finds something interesting (Optional: remove 'if' to save everything)
    # We save everything now to ensure you get images.
    
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 4, 1); plt.title(f"Original"); plt.imshow(original_resized, cmap='gray'); plt.axis('off')
    plt.subplot(1, 4, 2); plt.title("AI Mask"); plt.imshow(pred_mask, cmap='Reds'); plt.axis('off')
    plt.subplot(1, 4, 3); plt.title("Pulp Logic"); plt.imshow(pulp_vis, cmap='Blues'); plt.axis('off')
    plt.subplot(1, 4, 4); plt.title(f"Risk: {risk.split('(')[0]}"); plt.imshow(original_resized, cmap='gray'); plt.imshow(pred_mask, cmap='Reds', alpha=0.5); plt.imshow(pulp_vis, cmap='Blues', alpha=0.3); plt.axis('off')
    
    # Save with unique name
    risk_label = risk.split()[0] # CRITICAL, MODERATE, or LOW
    save_name = f"result_{index}_{filename}_{risk_label}.png"
    save_path = os.path.join(OUTPUT_DIR, save_name)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# --- MAIN LOOP ---
all_files = os.listdir(IMAGE_DIR)
images = [f for f in all_files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

# Shuffle them so you get a mix of random images from the dataset
random.shuffle(images)

# Pick first 20 images
process_list = images[:MAX_IMAGES]

print(f"DEBUG: Found {len(images)} total images. Processing {len(process_list)} of them...")

for i, filename in enumerate(process_list):
    full_path = os.path.join(IMAGE_DIR, filename)
    process_single_image(full_path, filename, i+1)

print("-" * 30)
print(f"DONE! Check '{OUTPUT_DIR}' - You should have {len(process_list)} images now.")