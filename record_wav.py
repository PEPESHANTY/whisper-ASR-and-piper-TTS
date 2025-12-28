# record_wav.py
import argparse, sounddevice as sd, soundfile as sf, numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="english_sample.wav")
    ap.add_argument("--sec", type=float, default=8.0, help="recording length (seconds)")
    ap.add_argument("--sr", type=int, default=16000, help="sample rate")
    ap.add_argument("--device", type=str, default=None, help="input device index/name (optional)")
    args = ap.parse_args()

    print(f"Recording {args.sec}s at {args.sr} Hz… Speak clearly in English.")
    audio = sd.rec(int(args.sec * args.sr), samplerate=args.sr, channels=1,
                   dtype="float32", device=args.device)
    sd.wait()
    sf.write(args.out, np.squeeze(audio), args.sr)
    print(f"Saved: {args.out}")

if __name__ == "__main__":
    main()
