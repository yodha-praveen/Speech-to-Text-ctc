import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualCNN(nn.Module):
    """2D Residual CNN block over (batch, channels, freq, time)."""
    def __init__(self, channels: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.gelu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = self.bn2(self.conv2(x))
        return F.gelu(x + residual)


class SpeechRecognitionModel(nn.Module):
    """2D-CNN + BiGRU + Linear/LogSoftmax for CTC Speech Recognition."""
    def __init__(
        self,
        n_mels: int = 64,
        num_classes: int = 29,
        cnn_channels: int = 32,
        rnn_hidden: int = 256,
        rnn_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        # Downsample frequency & time by 2x: (B, 1, 64, T) -> (B, 32, 32, T')
        self.stem = nn.Sequential(
            nn.Conv2d(1, cnn_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(cnn_channels),
            nn.GELU(),
        )
        self.res_blocks = nn.Sequential(
            ResidualCNN(cnn_channels, dropout=0.1),
            ResidualCNN(cnn_channels, dropout=0.1),
        )

        freq_after_cnn = (n_mels + 1) // 2
        cnn_out_dim = cnn_channels * freq_after_cnn

        self.proj = nn.Sequential(
            nn.Linear(cnn_out_dim, rnn_hidden),
            nn.LayerNorm(rnn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.rnn = nn.GRU(
            input_size=rnn_hidden,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if rnn_layers > 1 else 0.0,
        )

        self.classifier = nn.Linear(rnn_hidden * 2, num_classes)

    def get_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Exact time-frame lengths after stride=2 stem conv."""
        return (input_lengths + 1) // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, n_mels, T)
        x = self.stem(x)
        x = self.res_blocks(x)

        # (B, C, F', T') -> (B, T', C * F')
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)

        x = self.proj(x)
        x, _ = self.rnn(x)                 # (B, T', rnn_hidden * 2)
        logits = self.classifier(x)        # (B, T', num_classes)
        return F.log_softmax(logits, dim=-1)