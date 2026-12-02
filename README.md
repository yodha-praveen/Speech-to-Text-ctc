# End-to-End Real-Time Speech-to-Text Engine (PyTorch + CTC)

An end-to-end Automatic Speech Recognition (ASR) system built in **PyTorch**, progressing from a **from-scratch 2D Residual CNN + BiGRU + CTC** acoustic model to **Transfer Learning with `Wav2Vec2` + BiGRU**, complete with custom CTC Prefix Beam Search, speaker-disjoint evaluation, error analysis, and real-time CPU microphone inference.

---

## Architectures Implemented

1. **From-Scratch Acoustic Model (`src/model.py`):**
   ```text
   Raw Audio (16 kHz)
     └─▶ Log-Mel Spectrogram (64 mel bins × T)
           └─▶ 2D Residual CNN (stride=2 downsampling + BatchNorm + GELU)
                 └─▶ 2-Layer Bidirectional GRU
                       └─▶ Linear + LogSoftmax ─▶ CTC Loss / Beam Search
   ```

2. **Transfer Learning Upgrade (`src/wav2vec_model.py`):**
   ```text
   Raw Audio (16 kHz)
     └─▶ Frozen Pretrained Wav2Vec2_Base Encoder (768-dim features)
           └─▶ Projection + LayerNorm + 2-Layer BiGRU
                 └─▶ Linear + LogSoftmax ─▶ CTC Loss / Beam Search
   ```

---

## Key Engineering Highlights
* **Speaker-Disjoint Data Splitting:** Validation splits are grouped by `speaker_id` so the model is always evaluated on unseen voices.
* **Regularization & Optimization:** SpecAugment (Frequency & Time Masking), `AdamW` weight decay, `OneCycleLR` warmup + cosine decay, and gradient norm clipping (`1.0`).
* **Custom CTC Decoders (`src/decoder.py`):** Implemented both **Greedy Decoding** and **CTC Prefix Beam Search** (`beam_width=10`) from scratch in Python/PyTorch, evaluated with `jiwer` (CER & WER).
* **Error Analysis (`notebooks/02_error_analysis.ipynb`):** Plotted training/validation curves, compared Greedy vs. Beam Search, and analyzed phonetic spelling errors vs. domain mismatch.
* **Real-Time CPU Inference (`src/infer_mic.py`):** Live microphone recording and transcription on an Intel i7 CPU (~180–230 ms inference latency per 4s clip).

---

## Results (LibriSpeech `dev-clean`, Speaker-Disjoint Validation)

| Model | Decoder | Val CER | Val WER |
|---|---|---|---|
| 2D-CNN + BiGRU (From Scratch, 20 epochs) | Greedy | 0.285 | 0.713 |
| 2D-CNN + BiGRU (From Scratch, 20 epochs) | Prefix Beam Search (width=10) | 0.281 | 0.695 |
| **Wav2Vec2 + BiGRU (Transfer Learning, 10 epochs)** | Greedy | **0.198** | **0.591** |

---

## Project Structure
```text
├── notebooks/
│   ├── 01_explore.ipynb          # Spectrogram visualization & batching checks
│   └── 02_error_analysis.ipynb   # Loss curves, Greedy vs Beam, worst-case analysis
├── src/
│   ├── dataset.py                # TextTransform, Log-Mel Spectrograms, collate_fn
│   ├── model.py                  # 2D Residual CNN + BiGRU + CTC model
│   ├── wav2vec_model.py          # Frozen Wav2Vec2 + BiGRU transfer learning model
│   ├── decoder.py                # CTC Greedy & Prefix Beam Search + CER/WER metrics
│   ├── train.py                  # From-scratch training loop with SpecAugment
│   ├── train_transfer.py         # Transfer learning training loop
│   └── infer_mic.py              # Real-time CPU microphone transcription
└── README.md
```

---

## Setup & Usage

### 1. Install Dependencies
```bash
pip install torch torchaudio soundfile numpy matplotlib tqdm jiwer sounddevice jupyter
```

### 2. Train
```bash
# From-scratch 2D-CNN + BiGRU
python -m src.train --url dev-clean --epochs 20 --batch-size 16

# Transfer learning (Wav2Vec2 + BiGRU)
python -m src.train_transfer --url dev-clean --epochs 10 --batch-size 16
```

### 3. Live Microphone Inference (CPU)
```bash
# Using the Wav2Vec2 + BiGRU model
python -m src.infer_mic --model-type wav2vec2 --seconds 4 --decoder beam

# Using the from-scratch 2D-CNN + BiGRU model
python -m src.infer_mic --model-type cnn --seconds 4 --decoder beam
```

---

## Future Improvements
* Scale training to `train-clean-100` / `train-clean-360` for stronger open-vocabulary word accuracy.
* Integrate an n-gram language model (e.g., KenLM) during CTC beam search to resolve phonetic spelling errors.