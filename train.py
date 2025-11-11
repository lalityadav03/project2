import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from feature_extraction import extract_features
from model import BiLSTM_Transformer_Model

# ---------- 1️⃣ Custom Dataset ----------
class AudioDataset(Dataset):
    def __init__(self, real_dir, fake_dir):
        self.data = []
        self.labels = []

        # Label: real = 0, fake = 1
        for f in os.listdir(real_dir):
            if f.endswith(".wav"):
                self.data.append(os.path.join(real_dir, f))
                self.labels.append(0)
        for f in os.listdir(fake_dir):
            if f.endswith(".wav"):
                self.data.append(os.path.join(fake_dir, f))
                self.labels.append(1)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path = self.data[idx]
        label = float(self.labels[idx])
        features = extract_features(path)  # (1536,)
        features = torch.tensor(features, dtype=torch.float32).unsqueeze(0)  # (1, 1536)
        return features, torch.tensor(label, dtype=torch.float32)


# ---------- 2️⃣ Training Loop ----------
def train_model(real_dir="data/real", fake_dir="data/fake",
                epochs=5, batch_size=4, lr=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("🟢 Using device:", device)

    dataset = AudioDataset(real_dir, fake_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = BiLSTM_Transformer_Model().to(device)
    criterion = nn.BCELoss()  # binary classification loss
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for features, labels in dataloader:
            features, labels = features.to(device), labels.to(device)

            outputs = model(features).squeeze(1)  # (batch,)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {total_loss/len(dataloader):.4f}")

    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/deepfake_detector.pth")
    print("✅ Model saved successfully at models/deepfake_detector.pth")


if __name__ == "__main__":
    train_model()
