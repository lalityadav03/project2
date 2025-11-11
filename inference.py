import torch
import torch.nn as nn
import numpy as np
import librosa
import os
from transformers import Wav2Vec2Processor, Wav2Vec2Model

# -------- Device Setup --------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using device: {device}")

# -------- Load pretrained Wav2Vec2 for feature extraction --------
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").to(device)
wav2vec.eval()

# -------- Model definition (same as train.py) --------
class BiLSTMModel(nn.Module):
    def __init__(self, input_dim=1536, hidden_dim=128, num_layers=2):
        super(BiLSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return self.sigmoid(out)

# -------- Load trained model weights --------
model = BiLSTMModel()
# model.load_state_dict(torch.load("models/bilstm_model.pth", map_location=device))
print("⚠️ No trained model found — using randomly initialized weights for demo mode.")

model.to(device)
model.eval()

# -------- Feature Extraction + Prediction --------
def predict_audio(file_path, max_seconds=10):
    # 1. Load and preprocess audio
    audio, sr = librosa.load(file_path, sr=16000)
    # Normalize
    audio = (audio - np.mean(audio)) / (np.std(audio) + 1e-9)
    # Truncate
    max_len = 16000 * max_seconds
    audio = audio[:max_len]

    # 2. Extract Wav2Vec2 embeddings
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = wav2vec(**inputs)
        last_hidden = outputs.last_hidden_state  # (1, T, 768)
        mean_emb = last_hidden.mean(dim=1)
        std_emb = last_hidden.std(dim=1)
        features = torch.cat((mean_emb, std_emb), dim=1)  # (1, 1536)

    # 3. BiLSTM prediction
    with torch.no_grad():
        # reshape to (batch, seq_len=1, input_dim)
        preds = model(features.unsqueeze(1))
        prob = preds.item()
        prediction = 1 if prob >= 0.5 else 0  # 1 = Fake, 0 = Real

    print(f"🧩 Prediction: {'FAKE' if prediction == 1 else 'REAL'} ({prob:.3f} confidence)")
    return prediction, prob

# -------- Example usage --------
if __name__ == "__main__":
    audio_path = r"C:\Users\lalit\OneDrive\Desktop\deepfake\myvoice.wav"


    if os.path.exists(audio_path):
        predict_audio(audio_path)
    else:
        print("⚠️ Audio file not found! Update the path to a valid .wav file.")
