import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import cv2
import albumentations as A

# Import your scripts
from multi_task_model import MultiTaskDentalNet
from multi_task_loader import EndoDataset

# 1. SETUP
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Generating Grad-CAM on: {DEVICE}")

model = MultiTaskDentalNet(num_classes=3).to(DEVICE)
model.load_state_dict(torch.load("multitask_dental_model.pth", map_location=torch.device(DEVICE)))
model.eval()

# 2. GRAD-CAM HOOKS
gradients = None
activations = None

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

def forward_hook(module, input, output):
    global activations
    activations = output

# Hook into the encoder
target_layer = model.encoder4
target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

# 3. LOAD DATA
test_transform = A.Compose([A.Resize(256, 256)])
dataset = EndoDataset(root_dir="dataset", transform=test_transform)
loader = DataLoader(dataset, batch_size=1, shuffle=True)

print("Looking for Classification Attention...")

for i, (images, masks, labels) in enumerate(loader):
    images = images.to(DEVICE)
    labels = labels.to(DEVICE)
    
    # Forward Pass
    pred_masks, pred_labels = model(images)
    
    # Get score for the predicted class
    score = pred_labels[:, pred_labels.argmax(dim=1)].sum()
    
    # Backward Pass
    model.zero_grad()
    score.backward()
    
    # --- FIX IS HERE: FORCE EVERYTHING TO CPU ---
    # 1. Move gradients to CPU immediately
    gradients_cpu = gradients.detach().cpu()
    pooled_gradients = torch.mean(gradients_cpu, dim=[0, 2, 3])
    
    # 2. Move activations to CPU immediately
    act = activations.detach().cpu()
    
    # 3. Apply the weights (Now both are on CPU, so this works!)
    for j in range(512):
        act[:, j, :, :] *= pooled_gradients[j]
        
    # 4. Generate Heatmap
    heatmap = torch.mean(act, dim=1).squeeze()
    heatmap = np.maximum(heatmap.numpy(), 0) # ReLU
    heatmap /= np.max(heatmap) + 1e-6 # Normalize

    # --- VISUALIZATION ---
    img_disp = images[0].cpu().permute(1, 2, 0).numpy()
    
    # Resize heatmap to 256x256
    heatmap = cv2.resize(heatmap, (256, 256))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    img_disp_255 = np.uint8(255 * img_disp)
    
    superimposed_img = heatmap * 0.4 + img_disp_255
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)