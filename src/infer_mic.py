import soundfile as sf
import argparse
import time
import numpy as np
import sounddevice as sd
import torch
import torchaudio

from src.dataset import TextTransform
from src.decoder import beam_search_decode, greedy_decode
from src.model import SpeechRecognitionModel


def preprocess_audio(audio: np.ndarray, mel_transform: torchaudio.transforms.MelSpectrogram) -> torch.Tensor:
    """Converts 1D 16kHz float32 numpy audio into (1, 1, 64, T) normalized tensor."""
    waveform = torch.from_numpy(audio).float().unsqueeze(0)  # (1, samples)
    spec = mel_transform(waveform)                           # (1, 64, T)
    log_spec = torch.log(spec + 1e-9)
    log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-9)
    return log_spec.unsqueeze(0)                             # (1, 1, 64, T)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--decoder", type=str, choices=["greedy", "beam"], default="beam")
    args = parser.parse_args()

    device = torch.device("cpu")
    tt = TextTransform()
    model = SpeechRecognitionModel(n_mels=64, num_classes=len(tt)).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=400, hop_length=160, n_mels=64
    )

    print("Model loaded on CPU! Press Enter to record (or type 'q' + Enter to quit).")
    while True:
        cmd = input("\n> ")
        if cmd.strip().lower() == "q":
            break

        print(f"Listening for {args.seconds}s... Speak clearly!")
        recording = sd.rec(int(args.seconds * 16000), samplerate=16000, channels=1, dtype="float32")
        sd.wait()

        audio = recording.squeeze(-1)
        peak = float(np.max(np.abs(audio)))
        print(f"Mic peak amplitude: {peak:.4f} (should be > 0.05)")
        sf.write("debug_mic.wav", audio, 16000)

        t0 = time.time()
        x = preprocess_audio(recording.squeeze(-1), mel_transform)
        in_len = torch.tensor([x.shape[-1]], dtype=torch.long)

        with torch.no_grad():
            log_probs = model(x)
            out_len = model.get_output_lengths(in_len)
            if args.decoder == "beam":
                text = beam_search_decode(log_probs, out_len, tt, beam_width=10)[0]
            else:
                text = greedy_decode(log_probs, out_len, tt)[0]

        latency_ms = (time.time() - t0) * 1000
        print(f"Transcript ({latency_ms:.0f} ms): {text}")


if __name__ == "__main__":
    main()