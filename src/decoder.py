import math
from collections import defaultdict
import torch
from jiwer import cer, wer
from src.dataset import TextTransform


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def greedy_decode(
    log_probs: torch.Tensor,
    output_lengths: torch.Tensor,
    text_transform: TextTransform,
) -> list[str]:
    """Collapses repeated characters and removes <blank> (index 0)."""
    preds = torch.argmax(log_probs, dim=-1)
    decoded = []
    for i in range(preds.shape[0]):
        seq = preds[i, : output_lengths[i]].tolist()
        collapsed, prev = [], None
        for idx in seq:
            if idx != prev and idx != text_transform.blank_idx:
                collapsed.append(idx)
            prev = idx
        decoded.append(text_transform.int_to_text(collapsed))
    return decoded


def beam_search_decode(
    log_probs: torch.Tensor,
    output_lengths: torch.Tensor,
    text_transform: TextTransform,
    beam_width: int = 10,
) -> list[str]:
    """CTC Prefix Beam Search decoder."""
    blank = text_transform.blank_idx
    decoded = []

    for i in range(log_probs.shape[0]):
        T_len = int(output_lengths[i].item())
        probs_seq = log_probs[i, :T_len].tolist()

        # prefix_tuple -> (log_p_blank, log_p_non_blank)
        beam = {(): (0.0, -math.inf)}

        for t in range(T_len):
            next_beam = defaultdict(lambda: (-math.inf, -math.inf))
            frame_probs = probs_seq[t]

            for prefix, (p_b, p_nb) in beam.items():
                p_total = _log_add(p_b, p_nb)

                # 1. Extend with <blank>
                n_b, n_nb = next_beam[prefix]
                next_beam[prefix] = (_log_add(n_b, p_total + frame_probs[blank]), n_nb)

                # 2. Extend with non-blank character
                end_t = prefix[-1] if prefix else None
                for c in range(len(frame_probs)):
                    if c == blank:
                        continue
                    if c == end_t:
                        # Stay on same prefix (from non-blank)
                        nb_b, nb_nb = next_beam[prefix]
                        next_beam[prefix] = (nb_b, _log_add(nb_nb, p_nb + frame_probs[c]))
                        # Emit repeated char (must pass through blank)
                        new_p = prefix + (c,)
                        nb_b2, nb_nb2 = next_beam[new_p]
                        next_beam[new_p] = (nb_b2, _log_add(nb_nb2, p_b + frame_probs[c]))
                    else:
                        new_p = prefix + (c,)
                        nb_b2, nb_nb2 = next_beam[new_p]
                        next_beam[new_p] = (nb_b2, _log_add(nb_nb2, p_total + frame_probs[c]))

            # Keep top beam_width prefixes
            sorted_beam = sorted(
                next_beam.items(),
                key=lambda item: _log_add(item[1][0], item[1][1]),
                reverse=True,
            )
            beam = dict(sorted_beam[:beam_width])

        best_prefix = max(beam.items(), key=lambda item: _log_add(item[1][0], item[1][1]))[0]
        decoded.append(text_transform.int_to_text(list(best_prefix)))

    return decoded


def compute_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Computes Character Error Rate (CER) and Word Error Rate (WER)."""
    valid_pairs = [(r, p) for r, p in zip(references, predictions) if len(r.strip()) > 0]
    if not valid_pairs:
        return {"cer": 1.0, "wer": 1.0}
    refs, preds = zip(*valid_pairs)
    return {"cer": cer(list(refs), list(preds)), "wer": wer(list(refs), list(preds))}