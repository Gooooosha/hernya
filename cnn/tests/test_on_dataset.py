import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

from cnn.arch import SimpleCNN
from cnn.dataset_spliter import test_loader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SimpleCNN()
model.load_state_dict(torch.load("model_weights.pth", map_location=device))
model.to(device)
model.eval()

criterion = nn.BCELoss()

all_labels = []
all_preds = []
all_probs = []
total_loss = 0.0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item()

        probs = outputs.cpu().numpy()
        preds = (probs > 0.5).astype(int)
        labels_np = labels.cpu().numpy()

        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels_np)

all_probs = np.array(all_probs).flatten()
all_preds = np.array(all_preds).flatten()
all_labels = np.array(all_labels).flatten()

avg_loss = total_loss / len(test_loader)
accuracy = accuracy_score(all_labels, all_preds)
conf_matrix = confusion_matrix(all_labels, all_preds)
roc_auc = roc_auc_score(all_labels, all_probs)

print(f"\nTest Loss: {avg_loss:.4f}")
print(f"Accuracy : {accuracy:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")
print("Confusion Matrix:")
print(conf_matrix)

fpr, tpr, _ = roc_curve(all_labels, all_probs)

cm_norm = conf_matrix.astype(float) / conf_matrix.sum(axis=1, keepdims=True)

clean_probs = all_probs[all_labels == 0]
stego_probs = all_probs[all_labels == 1]

fig, axs = plt.subplots(1, 3, figsize=(18, 5))

axs[0].plot(fpr, tpr, lw=2)
axs[0].plot([0, 1], [0, 1], '--', lw=1)
axs[0].set_title(f'ROC Curve (AUC = {roc_auc:.4f})')
axs[0].set_xlabel('False Positive Rate')
axs[0].set_ylabel('True Positive Rate')
axs[0].grid(True)

im = axs[1].imshow(cm_norm, cmap='coolwarm', vmin=0, vmax=1)
axs[1].set_title('Normalized Confusion Matrix')
axs[1].set_xticks([0, 1])
axs[1].set_yticks([0, 1])
axs[1].set_xticklabels(['Clean', 'Stego'])
axs[1].set_yticklabels(['Clean', 'Stego'])
axs[1].set_xlabel('Predicted label')
axs[1].set_ylabel('True label')

for i in range(2):
    for j in range(2):
        axs[1].text(
            j, i,
            f"{conf_matrix[i, j]}\n({cm_norm[i, j]:.2f})",
            ha="center",
            va="center",
            color="white" if cm_norm[i, j] > 0.5 else "black"
        )

axs[2].hist(clean_probs, bins=50, alpha=0.6, density=True, label='Clean')
axs[2].hist(stego_probs, bins=50, alpha=0.6, density=True, label='Stego')
axs[2].set_title('Output Probability Distributions')
axs[2].set_xlabel('Predicted probability')
axs[2].set_ylabel('Density')
axs[2].legend()
axs[2].grid(True)

plt.tight_layout()
plt.show()
