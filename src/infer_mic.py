import argparse
import time
import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
import torchaudio

from src.dataset import TextTransform
from src.decoder import beam_search_decode, greedy_decode
from src.model import SpeechRecognitionModel
from src.wav2vec_model import Wav2Vec2BiGRU


def preprocess_cnn(audio: np.ndarray, mel_transform: torchaudio.transforms.MelSpectrogram) -> torch.Tensor:
    waveform = torch.from_numpy(audio).float().unsqueeze(0)
    spec = mel_transform(waveform)
    log_spec = torch.log(spec + 1e-9)
    log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-9)
    return log_spec.unsqueeze(0)  # (1, 1, 64, T)


def preprocess_wav2vec(audio: np.ndarray) -> torch.Tensor:
    wav = torch.from_numpy(audio).float()
    wav = (wav - wav.mean()) / (wav.std() + 1e-9)
    return wav.unsqueeze(0)  # (1, samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", type=str, choices=["cnn", "wav2vec2"], default="wav2vec2")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--decoder", type=str, choices=["greedy", "beam"], default="beam")
    args = parser.parse_args()

    if args.checkpoint is None:
        args.checkpoint = (
            "checkpoints/best_wav2vec_model.pt" if args.model_type == "wav2vec2" else "checkpoints/best_model.pt"
        )

    device = torch.device("cpu")
    tt = TextTransform()

    if args.model_type == "wav2vec2":
        model = Wav2Vec2BiGRU(num_classes=len(tt)).to(device)
    else:
        model = SpeechRecognitionModel(n_mels=64, num_classes=len(tt)).to(device)

    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=400, hop_length=160, n_mels=64
    )

    print(f"Loaded {args.model_type} model on CPU! Press Enter to record (or 'q' + Enter to quit).")
    while True:
        cmd = input("\n> ")
        if cmd.strip().lower() == "q":
            break

        print(f"Listening for {args.seconds}s... Speak clearly!")
        recording = sd.rec(int(args.seconds * 16000), samplerate=16000, channels=1, dtype="float32")
        sd.wait()

        audio = recording.squeeze(-1)
        peak = float(np.max(np.abs(audio)))
        print(f"Mic peak amplitude: {peak:.4f}")
        sf.write("debug_mic.wav", audio, 16000)

        t0 = time.time()
        with torch.no_grad():
            if args.model_type == "wav2vec2":
                wav = preprocess_wav2vec(audio)
                in_len = torch.tensor([wav.shape[-1]], dtype=torch.long)
                log_probs, out_len = model(wav, in_len)
            else:
                x = preprocess_cnn(audio, mel_transform)
                in_len = torch.tensor([x.shape[-1]], dtype=torch.long)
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