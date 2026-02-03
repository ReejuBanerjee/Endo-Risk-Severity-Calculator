import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import cv2
import albumentations as A
import sys

# Import your scripts
from multi_task_model import MultiTaskDentalNet
from multi_task_loader import EndoDataset

# 1. SETUP
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Generating Grad-CAM on: {DEVICE}")

# Load Model
print("Step 1: Loading Model...")
model = MultiTaskDentalNet(num_classes=3).to(DEVICE)
try:
    model.load_state_dict(torch.load("multitask_dental_model.pth", map_location=torch.device(DEVICE)))
    print("✅ Model weights loaded.")
except:
    print("❌ Error: Could not load 'multitask_dental_model.pth'")
    sys.exit()

model.eval()

# 2. THE SIMPLER HOOK (No Backward Hook needed)
activations = None

def forward_hook(module, input, output):
    global activations
    activations = output
    # CRITICAL FIX: Allow us to read gradients from this specific layer later
    activations.retain_grad()

# Hook into the encoder
print("Step 2: Registering Hooks...")
target_layer = model.encoder4
target_layer.register_forward_hook(forward_hook)

# 3. LOAD DATA
print("Step 3: Loading Data...")
test_transform = A.Compose([A.Resize(256, 256)])
# num_workers=0 prevents Windows threading freeze
dataset = EndoDataset(root_dir="dataset", transform=test_transform)
loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0) 

print("Step 4: Starting Loop (Looking for 5 images)...")

for i, (images, masks, labels) in enumerate(loader):
    print(f"--- Processing Image {i+1} ---")
    
    images = images.to(DEVICE)
    labels = labels.to(DEVICE)
    
    # Forward Pass
    model.zero_grad()
    pred_masks, pred_labels = model(images)
    
    # Get the "Judge's Score" for the predicted class
    prediction_score = pred_labels[:, pred_labels.argmax(dim=1)].sum()
    
    # Backward Pass (Calculates the "Why")
    print("   Calculating Gradients...")
    prediction_score.backward()
    
    # --- EXTRACT DATA (ROBUST METHOD) ---
    print("   Extracting Heatmap...")
    
    # 1. Get Gradients from the saved activation
    gradients = activations.grad 
    
    # 2. Move everything to CPU safely
    gradients = gradients.detach().cpu()
    act = activations.detach().cpu()
    
    # 3. Pool the gradients (Average importance of each channel)
    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
    
    # 4. Weight the channels
    for j in range(512):
        act[:, j, :, :] *= pooled_gradients[j]
        
    # 5. Average to get final heatmap
    heatmap = torch.mean(act, dim=1).squeeze()
    heatmap = np.maximum(heatmap.numpy(), 0) # Remove negatives (ReLU)
    heatmap /= np.max(heatmap) + 1e-6 # Normalize to 0-1

    # --- VISUALIZATION ---
    print("   Saving Image...")
    img_disp = images[0].cpu().permute(1, 2, 0).numpy()
    
    # Resize heatmap to match image
    heatmap = cv2.resize(heatmap, (256, 256))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    img_disp_255 = np.uint8(255 * img_disp)
    
    superimposed_img = heatmap * 0.4 + img_disp_255
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    # Plotting
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img_disp)
    plt.title("Original X-Ray")
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(heatmap)
    plt.title("Grad-CAM (Judge's Attention)")
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(superimposed_img)
    plt.title("Overlay")
    plt.axis('off')
    
    filename = f"gradcam_v2_result_{i}.png"
    plt.savefig(filename)
    plt.close()
    
    print(f"✅ Saved {filename}")
    
    if i >= 4: # Stop after 5 images (0 to 4)
        print("Finished 5 images.")
        break

print("\n🎉 DONE! Check your folder for 'gradcam_v2_result_0.png'")