import torch
import torch.nn as nn

class BiLSTM_Transformer_Model(nn.Module):
    def __init__(self, input_dim=1536, hidden_dim=256, num_layers=2,
                 num_heads=4, dropout=0.3):
        super(BiLSTM_Transformer_Model, self).__init__()

        # --- BiLSTM layer ---
        self.bilstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=True,
            batch_first=True
        )

        # --- Transformer Encoder ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim * 2,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # --- Fully connected classifier ---
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),   # binary output
            nn.Sigmoid()                # probability of fake
        )

    def forward(self, x):
        """
        x: (batch_size, seq_len, input_dim)
        output: (batch_size, 1) — probability of fake
        """
        lstm_out, _ = self.bilstm(x)              # (B, seq, 2*hidden)
        transformer_out = self.transformer(lstm_out)
        pooled = transformer_out.mean(dim=1)      # (B, 2*hidden)
        out = self.classifier(pooled)
        return out


# ✅ Example test
if __name__ == "__main__":
    model = BiLSTM_Transformer_Model()
    x = torch.randn(2, 1, 1536)  # batch=2, seq_len=1 (since pooled wav2vec)
    output = model(x)
    print("✅ Model output shape:", output.shape)
