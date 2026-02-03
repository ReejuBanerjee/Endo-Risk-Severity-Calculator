import torch
import cv2
import numpy as np
import os
import matplotlib
# Force standard backend to prevent display errors
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from scipy.spatial.distance import cdist

# --- 1. SETUP ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL_PATH = "dental_model.pth"
IMAGE_DIR = "./dataset/images"
OUTPUT_FILE = "final_result.png"

print(f"DEBUG: Running on {DEVICE}")

# --- 2. FIND IMAGE ---
# We prioritize "caries" images to show the Red Alert demo
all_files = os.listdir(IMAGE_DIR)
valid_images = [f for f in all_files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
caries_images = [f for f in valid_images if "caries" in f.lower()]

if caries_images:
    # Pick the first sick tooth found
    TEST_IMAGE_PATH = os.path.join(IMAGE_DIR, caries_images[0])
    print(f"DEBUG: Selected SICK tooth -> {caries_images[0]}")
elif valid_images:
    # Fallback to any tooth
    TEST_IMAGE_PATH = os.path.join(IMAGE_DIR, valid_images[0])
    print(f"DEBUG: Selected benign tooth -> {valid_images[0]}")
else:
    print("ERROR: No images found.")
    exit()

# --- 3. LOAD MODEL (INTERNET SAFE MODE) ---
print("DEBUG: Loading model (Offline Mode)...")
try:
    # encoder_weights=None prevents the internet connection crash
    model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=1, classes=1)
    model.to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print("DEBUG: Model loaded successfully.")
except Exception as e:
    print(f"CRITICAL ERROR LOADING MODEL: {e}")
    exit()

# --- 4. RISK LOGIC ---
def calculate_endo_risk(image, mask):
    h, w = image.shape
    caries_coords = np.argwhere(mask > 0.5)
    
    # If no cavity, return healthy
    if len(caries_coords) == 0:
        return "Healthy", "None", 0, np.zeros_like(image)

    # Heuristic: Find Pulp (Darkest 5% of center pixels)
    center_crop = image[:, int(w*0.35):int(w*0.65)] 
    threshold = np.percentile(center_crop, 5) 
    pulp_mask = np.zeros_like(image)
    pulp_indices = np.where(center_crop < threshold)
    pulp_mask[pulp_indices[0], pulp_indices[1] + int(w*0.35)] = 1
    
    pulp_coords = np.argwhere(pulp_mask > 0)
    if len(pulp_coords) == 0: return "Caries Detected", "Unknown", 0, pulp_mask

    # Distance Calc (Downsampled for speed)
    if len(caries_coords) > 500: caries_coords = caries_coords[::5] 
    if len(pulp_coords) > 500: pulp_coords = pulp_coords[::5]
    min_dist = np.min(cdist(caries_coords, pulp_coords))
    
    # Risk Thresholds
    if min_dist < 15: risk = "CRITICAL (Root Canal)"
    elif min_dist < 40: risk = "MODERATE (Deep Filling)"
    else: risk = "LOW (Simple Filling)"
        
    return "Caries Pos", risk, min_dist, pulp_mask

# --- 5. RUN & SAVE ---
print("DEBUG: Processing image...")
original = cv2.imread(TEST_IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
original_resized = cv2.resize(original, (256, 256))
input_tensor = torch.tensor(original_resized/255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    pred_mask = model(input_tensor)
    pred_mask = (pred_mask > 0.5).float().cpu().numpy()[0,0]

diagnosis, risk, dist, pulp_vis = calculate_endo_risk(original_resized, pred_mask)

print("-" * 30)
print(f"RESULT: {risk}")
print(f"Saving output to {OUTPUT_FILE}...")

# Create the Visualization Plot
plt.figure(figsize=(12, 4))
plt.subplot(1, 4, 1); plt.title("Original"); plt.imshow(original_resized, cmap='gray'); plt.axis('off')
plt.subplot(1, 4, 2); plt.title("AI Mask"); plt.imshow(pred_mask, cmap='Reds'); plt.axis('off')
plt.subplot(1, 4, 3); plt.title("Pulp Logic"); plt.imshow(pulp_vis, cmap='Blues'); plt.axis('off')
plt.subplot(1, 4, 4); plt.title(f"Result: {risk}"); plt.imshow(original_resized, cmap='gray'); plt.imshow(pred_mask, cmap='Reds', alpha=0.5); plt.imshow(pulp_vis, cmap='Blues', alpha=0.3); plt.axis('off')
plt.tight_layout()

# SAVE TO DISK
plt.savefig(OUTPUT_FILE)
print(f"SUCCESS! Open '{OUTPUT_FILE}' to see the result.")
print("-" * 30)