import os
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


class TextTransform:
    """Maps characters to integer IDs and back. Index 0 is reserved for CTC <blank>."""
    def __init__(self):
        # 0: <blank>, 1: space, 2: apostrophe, 3..28: a..z
        chars = ["<blank>", " ", "'"] + [chr(i) for i in range(ord("a"), ord("z") + 1)]
        self.char_to_idx = {c: i for i, c in enumerate(chars)}
        self.idx_to_char = {i: c for i, c in enumerate(chars)}
        self.blank_idx = 0

    def __len__(self):
        return len(self.char_to_idx)

    def text_to_int(self, text: str) -> list[int]:
        text = text.lower()
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def int_to_text(self, indices: list[int]) -> str:
        return "".join(self.idx_to_char[i] for i in indices if i != self.blank_idx)


class LibriSpeechDataset(Dataset):
    """Loads LibriSpeech audio and converts waveforms into Log-Mel Spectrograms."""
    def __init__(self, root: str = "./data", url: str = "dev-clean", n_mels: int = 64):
        os.makedirs(root, exist_ok=True)
        self.dataset = torchaudio.datasets.LIBRISPEECH(root=root, url=url, download=True)
        self.text_transform = TextTransform()
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_fft=400,       # 25 ms window at 16 kHz
            hop_length=160,  # 10 ms stride
            n_mels=n_mels,
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        rel_path, sample_rate, transcript, speaker_id, chapter_id, utterance_id = self.dataset.get_metadata(idx)
        audio_path = os.path.join(os.path.dirname(self.dataset._path), rel_path)
        audio_np, sample_rate = sf.read(audio_path, dtype="float32")
        waveform = torch.from_numpy(audio_np)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        else:
            waveform = waveform.T

        # Ensure mono 16 kHz
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != 16000:
            waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)

        # (1, n_mels, time) -> log-mel -> (time, n_mels) for padding
        spec = self.mel_spectrogram(waveform)
        log_spec = torch.log(spec + 1e-9).squeeze(0).transpose(0, 1)

        # Normalize per utterance (mean=0, std=1)
        log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-9)

        label = torch.tensor(self.text_transform.text_to_int(transcript), dtype=torch.long)
        return log_spec, label


def collate_fn(batch):
    """Pads variable-length spectrograms and text sequences into a single batch."""
    specs, labels, input_lengths, target_lengths = [], [], [], []

    for spec, label in batch:
        specs.append(spec)
        labels.append(label)
        input_lengths.append(spec.shape[0])   # number of time frames
        target_lengths.append(len(label))     # number of characters

    # Pad to (batch, max_time, n_mels) -> reshape to (batch, 1, n_mels, max_time) for 2D CNN
    specs_padded = pad_sequence(specs, batch_first=True).unsqueeze(1).transpose(2, 3)
    labels_padded = pad_sequence(labels, batch_first=True, padding_value=0)

    return (
        specs_padded,
        labels_padded,
        torch.tensor(input_lengths, dtype=torch.long),
        torch.tensor(target_lengths, dtype=torch.long),
    )