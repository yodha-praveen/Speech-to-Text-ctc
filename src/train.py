import argparse
import json
import os
import random
import time

import torch
import torch.nn as nn
import torchaudio.transforms as T
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.dataset import LibriSpeechDataset, TextTransform, collate_fn
from src.decoder import compute_metrics, greedy_decode
from src.model import SpeechRecognitionModel


def split_by_speaker(dataset: LibriSpeechDataset, val_ratio: float = 0.1, seed: int = 42):
    """Creates speaker-disjoint train and validation Subsets."""
    speaker_to_indices = {}
    for idx in range(len(dataset)):
        speaker_id = dataset.dataset.get_metadata(idx)[3]
        speaker_to_indices.setdefault(speaker_id, []).append(idx)

    speakers = list(speaker_to_indices.keys())
    random.Random(seed).shuffle(speakers)

    val_speaker_count = max(1, int(len(speakers) * val_ratio))
    val_speakers = set(speakers[:val_speaker_count])

    train_idx, val_idx = [], []
    for spk, indices in speaker_to_indices.items():
        if spk in val_speakers:
            val_idx.extend(indices)
        else:
            train_idx.extend(indices)

    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, spec_augment, device):
    model.train()
    total_loss = 0.0

    for specs, targets, in_lens, tgt_lens in tqdm(loader, desc="Train", leave=False):
        specs, targets = specs.to(device), targets.to(device)
        in_lens, tgt_lens = in_lens.to(device), tgt_lens.to(device)

        # Apply SpecAugment only during training
        specs = spec_augment(specs)

        optimizer.zero_grad()
        log_probs = model(specs)  # (B, T', C)
        out_lens = model.get_output_lengths(in_lens)

        # CTCLoss expects (T', B, C)
        loss = criterion(log_probs.transpose(0, 1), targets, out_lens, tgt_lens)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / max(1, len(loader))


@torch.no_grad()
def evaluate(model, loader, criterion, text_transform, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_refs = [], []

    for specs, targets, in_lens, tgt_lens in tqdm(loader, desc="Val", leave=False):
        specs, targets = specs.to(device), targets.to(device)
        in_lens, tgt_lens = in_lens.to(device), tgt_lens.to(device)

        log_probs = model(specs)
        out_lens = model.get_output_lengths(in_lens)
        loss = criterion(log_probs.transpose(0, 1), targets, out_lens, tgt_lens)
        total_loss += loss.item()

        preds = greedy_decode(log_probs, out_lens, text_transform)
        refs = [
            text_transform.int_to_text(targets[i, : tgt_lens[i]].tolist())
            for i in range(targets.shape[0])
        ]
        all_preds.extend(preds)
        all_refs.extend(refs)

    metrics = compute_metrics(all_preds, all_refs)
    return total_loss / max(1, len(loader)), metrics["cer"], metrics["wer"], all_refs, all_preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, default="dev-clean")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = use full dataset")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = LibriSpeechDataset(root="./data", url=args.url, n_mels=64)
    train_ds, val_ds = split_by_speaker(dataset, val_ratio=0.1)

    if args.max_samples > 0:
        train_ds = Subset(train_ds.dataset, train_ds.indices[: args.max_samples])
        val_ds = Subset(val_ds.dataset, val_ds.indices[: max(16, args.max_samples // 5)])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

    tt = TextTransform()
    model = SpeechRecognitionModel(n_mels=64, num_classes=len(tt)).to(device)
    criterion = nn.CTCLoss(blank=tt.blank_idx, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=max(1, len(train_loader))
    )
    spec_augment = nn.Sequential(
        T.FrequencyMasking(freq_mask_param=8),
        T.TimeMasking(time_mask_param=25),
    ).to(device)

    os.makedirs("checkpoints", exist_ok=True)
    best_cer = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, spec_augment, device)
        val_loss, val_cer, val_wer, refs, preds = evaluate(model, val_loader, criterion, tt, device)
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:02d}/{args.epochs} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"CER: {val_cer:.3f} | WER: {val_wer:.3f}"
        )
        print(f"  Ref : {refs[0][:90]}")
        print(f"  Pred: {preds[0][:90]}")

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "cer": val_cer, "wer": val_wer})
        with open("checkpoints/history.json", "w") as f:
            json.dump(history, f, indent=2)

        if val_cer < best_cer:
            best_cer = val_cer
            torch.save(model.state_dict(), "checkpoints/best_model.pt")
            print(f"  -> Saved new best model (CER: {best_cer:.3f})")


if __name__ == "__main__":
    main()