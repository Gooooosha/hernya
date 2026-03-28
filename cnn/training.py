import torch
from sklearn.metrics import accuracy_score, roc_auc_score

from arch import SimpleCNN
from dataset_spliter import train_loader


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SimpleCNN().to(device)
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    epochs = 50

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        all_labels = []
        all_probs = []
        all_preds = []

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            probs = outputs.detach().cpu().numpy()
            preds = (probs > 0.5).astype(int)
            labels_np = labels.detach().cpu().numpy()

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels_np)

        avg_loss = total_loss / len(train_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        try:
            roc_auc = roc_auc_score(all_labels, all_probs)
        except ValueError:
            roc_auc = float('nan')

        print(f"Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.4f} | ROC-AUC: {roc_auc:.4f}")

    torch.save(model.state_dict(), "tests/model_weights.pth")


if __name__ == "__main__":
    main()
