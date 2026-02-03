import os
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

# --- CONFIGURATION ---
DATA_DIR = './dataset'
EPOCHS = 5  # Keep it low for the hackathon (5-10 is enough for a demo)
BATCH_SIZE = 4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- DATASET CLASS ---
class DentalDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.images = sorted(os.listdir(os.path.join(root_dir, "images")))
        self.masks = sorted(os.listdir(os.path.join(root_dir, "masks")))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Load Image
        img_path = os.path.join(self.root_dir, "images", self.images[idx])
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (256, 256)) # Resize for speed
        image = image / 255.0 # Normalize 0-1
        image = np.expand_dims(image, axis=0) # Channel first (1, 256, 256)

        # Load Mask
        mask_path = os.path.join(self.root_dir, "masks", self.masks[idx])
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (256, 256))
        mask = mask / 255.0
        mask = (mask > 0.5).astype(np.float32) # Binary 0 or 1
        mask = np.expand_dims(mask, axis=0)

        return torch.tensor(image, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)

# --- TRAINING SETUP ---
dataset = DentalDataset(DATA_DIR)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# Define Model (U-Net with ResNet18 backbone)
model = smp.Unet(
    encoder_name="resnet18",        
    encoder_weights="imagenet",     
    in_channels=1,                  
    classes=1                       
)
model.to(DEVICE)

loss_fn = smp.losses.DiceLoss(mode='binary')
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# --- TRAINING LOOP ---
print("Starting Training...")
for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0
    for images, masks in loader:
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        
        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, masks)
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {epoch_loss/len(loader):.4f}")

# Save the model
torch.save(model.state_dict(), "dental_model.pth")
print("Model saved as dental_model.pth!")