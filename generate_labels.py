import os
import pandas as pd
import random

# Setup paths based on your screenshot
base_path = r"dataset"
image_dir = os.path.join(base_path, "images")

# Get all image filenames
files = [f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]

# Create a DataFrame
# We are creating 'Dummy' severity labels (0=Healthy, 1=Mild, 2=Severe) 
# because you don't have them yet. You can edit the CSV later!
df = pd.DataFrame({
    'filename': files,
    'severity': [random.randint(0, 2) for _ in range(len(files))] 
})

# Save to your dataset folder
csv_path = os.path.join(base_path, "metadata.csv")
df.to_csv(csv_path, index=False)
print(f"✅ Success! Created {csv_path} with {len(files)} entries.")