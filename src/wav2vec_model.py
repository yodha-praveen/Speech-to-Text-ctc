import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


class Wav2Vec2BiGRU(nn.Module):
    """Frozen pretrained Wav2Vec2 encoder + trainable BiGRU + CTC head."""
    def __init__(self, num_classes: int = 29, rnn_hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        bundle = torchaudio.pipelines.WAV2VEC2_BASE
        self.encoder = bundle.get_model()

        # Freeze pretrained encoder (Course 3: Transfer Learning)
        for param in self.encoder.parameters():
            param.requires_grad = False

        self.proj = nn.Sequential(
            nn.Linear(768, rnn_hidden),
            nn.LayerNorm(rnn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.rnn = nn.GRU(
            input_size=rnn_hidden,
            hidden_size=rnn_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.classifier = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, waveforms: torch.Tensor, wav_lengths: torch.Tensor):
        # Keep frozen encoder in eval mode
        self.encoder.eval()
        with torch.no_grad():
            features, out_lengths = self.encoder.extract_features(waveforms, lengths=wav_lengths)
            x = features[-1]  # (B, T', 768)

        x = self.proj(x)
        x, _ = self.rnn(x)
        logits = self.classifier(x)
        return F.log_softmax(logits, dim=-1), out_lengths