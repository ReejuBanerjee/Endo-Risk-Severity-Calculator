import matplotlib.pyplot as plt

# These are the numbers from your screenshots
epochs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
loss_values = [1.65, 1.37, 1.28, 1.25, 1.20, 1.15, 1.10, 1.11, 1.03, 0.99]

plt.figure(figsize=(8, 5))
plt.plot(epochs, loss_values, marker='o', color='b', label='Training Loss')
plt.title("Model Learning Curve (Loss over Time)")
plt.xlabel("Epochs")
plt.ylabel("Error (Loss)")
plt.grid(True)
plt.legend()
plt.savefig("training_chart.png")
print("Saved chart to training_chart.png")