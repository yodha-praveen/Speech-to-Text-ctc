import argparse
import json
import os
import time

import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from src.dataset import TextTransform
from src.decoder import compute_metrics, greedy_decode
from src.train import split_by_speaker
from src.wav2vec_model import Wav2Vec2BiGRU


class RawAudioDataset(Dataset):
    """Loads LibriSpeech raw 16 kHz waveforms for Wav2Vec2."""
    def __init__(self, root: str = "./data", url: str = "dev-clean"):
        os.makedirs(root, exist_ok=True)
        self.dataset = torchaudio.datasets.LIBRISPEECH(root=root, url=url, download=True)
        self.text_transform = TextTransform()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        rel_path, sr, transcript, *_ = self.dataset.get_metadata(idx)
        audio_path = os.path.join(os.path.dirname(self.dataset._path), rel_path)
        audio_np, sr = sf.read(audio_path, dtype="float32")
        wav = torch.from_numpy(audio_np)
        if wav.ndim > 1:
            wav = wav.mean(dim=-1)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, 16000).squeeze(0)

        # Normalize waveform for Wav2Vec2
        wav = (wav - wav.mean()) / (wav.std() + 1e-9)
        label = torch.tensor(self.text_transform.text_to_int(transcript), dtype=torch.long)
        return wav, label


def raw_collate_fn(batch):
    wavs, labels, wav_lens, tgt_lens = [], [], [], []
    for wav, label in batch:
        wavs.append(wav)
        labels.append(label)
        wav_lens.append(wav.shape[0])
        tgt_lens.append(len(label))
    return (
        pad_sequence(wavs, batch_first=True),
        pad_sequence(labels, batch_first=True, padding_value=0),
        torch.tensor(wav_lens, dtype=torch.long),
        torch.tensor(tgt_lens, dtype=torch.long),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, default="dev-clean")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ds = RawAudioDataset(root="./data", url=args.url)
    train_ds, val_ds = split_by_speaker(ds, val_ratio=0.1)
    workers = 2 if os.name != "nt" else 0

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=raw_collate_fn, num_workers=workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=raw_collate_fn, num_workers=workers)

    tt = TextTransform()
    model = Wav2Vec2BiGRU(num_classes=len(tt)).to(device)
    criterion = nn.CTCLoss(blank=tt.blank_idx, zero_infinity=True)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader)
    )

    os.makedirs("checkpoints", exist_ok=True)
    best_cer, history = float("inf"), []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        for wavs, targets, wav_lens, tgt_lens in tqdm(train_loader, desc="Train", leave=False):
            wavs, targets = wavs.to(device), targets.to(device)
            wav_lens, tgt_lens = wav_lens.to(device), tgt_lens.to(device)

            optimizer.zero_grad()
            log_probs, out_lens = model(wavs, wav_lens)
            loss = criterion(log_probs.transpose(0, 1), targets, out_lens, tgt_lens)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss, all_preds, all_refs = 0.0, [], []
        with torch.no_grad():
            for wavs, targets, wav_lens, tgt_lens in tqdm(val_loader, desc="Val", leave=False):
                wavs, targets = wavs.to(device), targets.to(device)
                wav_lens, tgt_lens = wav_lens.to(device), tgt_lens.to(device)
                log_probs, out_lens = model(wavs, wav_lens)
                val_loss += criterion(log_probs.transpose(0, 1), targets, out_lens, tgt_lens).item()
                all_preds.extend(greedy_decode(log_probs, out_lens, tt))
                all_refs.extend([tt.int_to_text(targets[i, :tgt_lens[i]].tolist()) for i in range(targets.shape[0])])

        metrics = compute_metrics(all_preds, all_refs)
        val_loss /= len(val_loader)
        print(f"Epoch {epoch:02d}/{args.epochs} ({time.time()-t0:.1f}s) | Train: {train_loss:.4f} | Val: {val_loss:.4f} | CER: {metrics['cer']:.3f} | WER: {metrics['wer']:.3f}")
        print(f"  Ref : {all_refs[0][:90]}\n  Pred: {all_preds[0][:90]}")

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **metrics})
        with open("checkpoints/history_wav2vec.json", "w") as f:
            json.dump(history, f, indent=2)

        if metrics["cer"] < best_cer:
            best_cer = metrics["cer"]
            torch.save(model.state_dict(), "checkpoints/best_wav2vec_model.pt")
            print(f"  -> Saved new best Wav2Vec2 model (CER: {best_cer:.3f})")


if __name__ == "__main__":
    main()