# Multi-Task Endodontic Risk Severity Calculator 🦷🤖

A Deep Learning project powered by **ResNet-34** that automates the assessment of dental X-rays. It simultaneously performs two critical tasks:
1.  **Severity Classification:** Diagnoses the risk level (Mild, Moderate, Severe).
2.  **Lesion Segmentation:** Visualizes the infected region (ROI).

---

## 📸 Visual Explainability (The "Why")
We use **Grad-CAM (Class Activation Mapping)** to look inside the "Black Box" of the AI.

### **Where to find the evidence:**
* **File:** `gradcam_v2_result_0.png` (Located in the root folder)
* **What it shows:** The image below proves the model is focusing on the **periodontal ligament and tooth roots** (Red/Yellow zones) rather than background noise.

![Grad-CAM Explainability Result](gradcam_v2_result_0.png)

---

## 📈 Training Performance
We trained the model using a **Multi-Task Loss function** (Dice Loss + Weighted Cross-Entropy) to handle class imbalance.

### **1. Total Convergence**
* **File:** `graph_combined.png`
* **Analysis:** The model reached a stable state after 10 epochs with a final loss of **0.99**.

![Total Loss Graph](graph_combined.png)

### **2. Task-Specific Performance**
* **File:** `graph_segmentation.png` & `graph_classification.png`
* **Analysis:** The Segmentation Head (Shape Detection) learned rapidly, while the Classification Head (Severity Diagnosis) required more epochs to fine-tune.

| Segmentation Loss | Classification Loss |
| :---: | :---: |
| ![Seg Graph](graph_segmentation.png) | ![Class Graph](graph_classification.png) |

---

## 📂 Project Structure for Judges
If you are looking for specific components, please refer to these files:

* **`multi_task_model.py`** 🧠
    * Contains the `MultiTaskDentalNet` class (The ResNet-34 Architecture).
* **`visualize_gradcam_v2.py`** 👁️
    * The script used to generate the attention heatmaps.
* **`train_dice_gpu.py`** ⚙️
    * The final training script implementing **Dice Loss** to fix the class imbalance problem.
* **`dataset/`** 📁
    * *(Note: The full dataset is excluded to adhere to GitHub file size limits, but the code structure remains visible).*

## 🛠️ How to Run
1.  Install dependencies: `pip install torch torchvision albumentations matplotlib opencv-python`
2.  Run the Grad-CAM visualizer: `python visualize_gradcam_v2.py`

---
*Developed as a Final Year Project using PyTorch & CUDA.*
