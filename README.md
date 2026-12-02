# End-to-End Speech-to-Text Engine (2D-CNN + BiGRU + CTC)

An end-to-end Automatic Speech Recognition (ASR) system built from scratch in **PyTorch**, converting 16 kHz raw audio into text via Log-Mel Spectrograms, a 2D Residual CNN, a Bidirectional GRU, and CTC Prefix Beam Search.

## Architecture
`Raw Audio (16 kHz)` → `Log-Mel Spectrogram (64 × T)` → `2D Residual CNN` → `2-Layer BiGRU` → `Linear + LogSoftmax` → `CTC Loss / Prefix Beam Search`

## Key Techniques
- **Speaker-Disjoint Splits:** Zero speaker overlap between training and validation sets.
- **Regularization & Optimization:** SpecAugment (Frequency & Time Masking), `AdamW`, `OneCycleLR`, and gradient clipping.
- **Decoding & Evaluation:** Custom Greedy and CTC Prefix Beam Search decoders evaluated with `jiwer` (CER & WER).
- **Real-Time CPU Inference:** Live microphone transcription script (`src/infer_mic.py`).

## Results (LibriSpeech `dev-clean`, 20 Epochs)
| Decoder | Val CER | Val WER |
|---|---|---|
| Greedy | 0.285 | 0.713 |
| Prefix Beam Search (width=10) | **0.281** | **0.695** |

## Usage
```bash
# Train
python -m src.train --url dev-clean --epochs 20 --batch-size 16

# Live Microphone Inference
python -m src.infer_mic --seconds 4 --decoder beam
```