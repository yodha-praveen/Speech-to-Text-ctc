import torch
from jiwer import cer, wer
from src.dataset import TextTransform


def greedy_decode(
    log_probs: torch.Tensor,
    output_lengths: torch.Tensor,
    text_transform: TextTransform,
) -> list[str]:
    """
    Collapses repeated characters and removes <blank> (index 0).
    log_probs: (B, T', num_classes)
    """
    preds = torch.argmax(log_probs, dim=-1)  # (B, T')
    decoded = []

    for i in range(preds.shape[0]):
        seq = preds[i, : output_lengths[i]].tolist()
        collapsed = []
        prev = None
        for idx in seq:
            if idx != prev and idx != text_transform.blank_idx:
                collapsed.append(idx)
            prev = idx
        decoded.append(text_transform.int_to_text(collapsed))

    return decoded


def compute_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Computes Character Error Rate (CER) and Word Error Rate (WER)."""
    valid_pairs = [(r, p) for r, p in zip(references, predictions) if len(r.strip()) > 0]
    if not valid_pairs:
        return {"cer": 1.0, "wer": 1.0}
    refs, preds = zip(*valid_pairs)
    return {
        "cer": cer(list(refs), list(preds)),
        "wer": wer(list(refs), list(preds)),
    }