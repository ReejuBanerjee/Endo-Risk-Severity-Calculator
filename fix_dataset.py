import os
import pandas as pd
import re
import random

# PATHS
base_dir = "dataset"
img_dir = os.path.join(base_dir, "images")
mask_dir = os.path.join(base_dir, "masks")

print(f"📂 Scanning: {img_dir}")

# Helper function to find numbers in a string
def extract_number(filename):
    # Finds the last number in the string (e.g., 'benign-10.png' -> '10')
    match = re.findall(r'\d+', filename)
    return match[-1] if match else None

# 1. GET FILES
images = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
masks = sorted([f for f in os.listdir(mask_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

# 2. BUILD MAPS BASED ON NUMBERS
# Map: {'10': 'benign-10.png'}
img_map = {}
for img in images:
    num = extract_number(img)
    if num:
        img_map[num] = img

# Map: {'10': 'benign-10-mask.png'}
mask_map = {}
for m in masks:
    num = extract_number(m)
    if num:
        mask_map[num] = m

print(f"found {len(images)} images -> {len(img_map)} numbered")
print(f"found {len(masks)} masks -> {len(mask_map)} numbered")

valid_pairs = []

# 3. MATCH BY NUMBER
for num, img_name in img_map.items():
    if num in mask_map:
        valid_pairs.append({
            'filename': img_name,
            'mask_filename': mask_map[num],
            'severity': random.randint(0, 2)
        })

print(f"\n✅ MATCHING COMPLETE.")
print(f"   Matched Pairs: {len(valid_pairs)}")

if len(valid_pairs) > 0:
    df = pd.DataFrame(valid_pairs)
    output_path = os.path.join(base_dir, "metadata.csv")
    df.to_csv(output_path, index=False)
    print(f"🎉 SUCCESS! Saved 'metadata.csv'. Now run train_multitask.py!")
else:
    print("❌ STILL FAILURE. Could not match numbers.")
    print(f"   Image Numbers found: {list(img_map.keys())[:5]}")
    print(f"   Mask Numbers found:  {list(mask_map.keys())[:5]}")