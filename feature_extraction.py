import torch
import torchaudio
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2Model
import os

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pretrained model and processor
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").to(device)
model.eval()

def extract_features(audio_path, max_seconds=10, save_path=None):
    # Load audio
    speech_array, sampling_rate = torchaudio.load(audio_path)

    # Convert stereo → mono
    if speech_array.shape[0] > 1:
        speech_array = torch.mean(speech_array, dim=0, keepdim=True)

    # Resample to 16kHz
    if sampling_rate != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=sampling_rate, new_freq=16000)
        speech_array = resampler(speech_array)

    # Normalize amplitude
    speech_array = (speech_array - speech_array.mean()) / (speech_array.std() + 1e-9)

    # Truncate long audio
    max_len = 16000 * max_seconds
    if speech_array.shape[1] > max_len:
        speech_array = speech_array[:, :max_len]

    # Prepare inputs
    inputs = processor(speech_array.squeeze(), sampling_rate=16000, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Extract embeddings
    with torch.no_grad():
        outputs = model(**inputs)
        last_hidden = outputs.last_hidden_state  # (B, T, hidden)
        mean_emb = last_hidden.mean(dim=1)
        std_emb = last_hidden.std(dim=1)
        embeddings = torch.cat((mean_emb, std_emb), dim=1).squeeze().cpu().numpy()  # (2*hidden)

    if save_path:
        np.save(save_path, embeddings)

    return embeddings

if __name__ == "__main__":
    test_audio = "data/real/real1.wav"
    if os.path.exists(test_audio):
        features = extract_features(test_audio)
        print("✅ Features extracted successfully! Shape:", features.shape)
    else:
        print("⚠️ Please place a test audio file at:", test_audio)
