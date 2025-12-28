# vi_to_en_realtime.py
import os, io, time, threading, queue, argparse, requests, numpy as np
from pathlib import Path
import sounddevice as sd, soundfile as sf, webrtcvad

def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

def calibrate_ambient(sr: int, seconds: float, device):
    if device is not None:
        sd.default.device = (device, None)
    print(f"[calib] Listening {seconds:.1f}s to estimate ambient…")
    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="int16")
    sd.wait()
    x = audio.astype(np.float32).ravel()
    rms = float(np.sqrt(np.mean(x * x)) + 1e-6)
    print(f"[calib] Ambient RMS ≈ {rms:.1f}")
    return rms

def to_pcm_bytes(x_int16: np.ndarray) -> bytes:
    return x_int16.astype("<i2", copy=False).tobytes()

def extract_speech_frames(x_int16: np.ndarray, sr: int, vad: webrtcvad.Vad,
                          energy_thr: float, frame_ms: int = 20):
    frame_len = int(sr * frame_ms / 1000)
    total = len(x_int16)
    keep, kept_frames, i = [], 0, 0
    while i + frame_len <= total:
        frame = x_int16[i:i + frame_len]
        rms = np.sqrt(np.mean(frame.astype(np.float32) ** 2))
        if vad.is_speech(to_pcm_bytes(frame), sr) and (rms >= energy_thr):
            keep.append(frame); kept_frames += 1
        i += frame_len
    if not keep:
        return np.zeros((0,), dtype=np.int16), 0.0
    y = np.concatenate(keep, axis=0)
    kept_sec = kept_frames * frame_ms / 1000.0
    return y, kept_sec

def post_wav_bytes(endpoint: str, task: str, lang: str | None, wav_bytes: bytes) -> str:
    r = requests.post(
        endpoint,
        files={"file": ("chunk.wav", io.BytesIO(wav_bytes), "audio/wav")},
        data={"task": task, "language": (lang or ""), "return_timestamps": "false"},
        timeout=None,
    )
    r.raise_for_status()
    j = r.json()
    return (j.get("text") or "").strip() if isinstance(j, dict) else str(j)

def uploader_loop(q, out_path: Path, endpoint: str, task: str, lang: str | None):
    while True:
        item = q.get()
        if item is None:
            q.task_done(); break
        try:
            txt = post_wav_bytes(endpoint, task, lang, item)
            if txt:
                print(txt, flush=True)
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(txt + "\n")
        except Exception as e:
            print(f"[uploader] error: {e}")
        finally:
            q.task_done()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:9000/transcribe")
    ap.add_argument("--sec", type=float, default=6.0, help="recording window length (s)")  # shorter window = lower latency
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--lang", choices=["", "en", "vi", "hi"], default="vi",  # default VIETNAMESE source
                    help="source language hint for Whisper ('' = auto)")
    ap.add_argument("--task", choices=["transcribe", "translate"], default="translate",
                    help="translate = Whisper translates to ENGLISH only")  # default TRANSLATE → English
    ap.add_argument("--vad_mode", type=int, choices=[0,1,2,3], default=1, help="3 = most aggressive")
    ap.add_argument("--energy_mult", type=float, default=1.1, help="ambient * multiplier")
    ap.add_argument("--energy_floor", type=float, default=20.0, help="min RMS threshold")
    ap.add_argument("--min_speech", type=float, default=0.06, help="min kept seconds to upload")
    ap.add_argument("--device", default=None, help="input device index or name")
    ap.add_argument("--debug", action="store_true", help="save debug WAVs under ./debug/")
    ap.add_argument("--debug_keep", type=int, default=0,
                    help="if >0, rotate window_N.wav & speech_N.wav (1..N). If 0, only last_* files.")
    args = ap.parse_args()

    transcripts_dir = Path("transcripts"); ensure_dir(transcripts_dir)
    out_path = transcripts_dir / f"transcript_{int(time.time())}.txt"
    out_path.write_text("", encoding="utf-8")

    if args.device is not None:
        sd.default.device = (args.device, None)

    ambient = calibrate_ambient(args.sr, 1.0, args.device)
    energy_thr = max(args.energy_floor, ambient * args.energy_mult)
    print(f"[cfg] task={args.task} (→ English), lang={args.lang or 'auto'}, vad_mode={args.vad_mode}, "
          f"energy_thr≈{energy_thr:.1f}, min_speech={args.min_speech}s")
    print(f"[run] {args.sec:.1f}s windows → {args.endpoint}\nTranscript: {out_path}\nCtrl+C to stop.\n")

    vad = webrtcvad.Vad(args.vad_mode)
    q = queue.Queue(maxsize=4)
    lang_hint = args.lang if args.lang != "" else None
    threading.Thread(target=uploader_loop,
                     args=(q, out_path, args.endpoint, args.task, lang_hint),
                     daemon=True).start()

    debug_dir = Path("debug")
    if args.debug: ensure_dir(debug_dir)

    try:
        win = 0
        while True:
            win += 1
            audio = sd.rec(int(args.sec * args.sr), samplerate=args.sr, channels=1, dtype="int16")
            sd.wait()
            x = audio.reshape(-1)

            if args.debug:
                if args.debug_keep > 0:
                    idx = ((win - 1) % args.debug_keep) + 1
                    sf.write(debug_dir / f"window_{idx:02d}.wav", x, args.sr)
                else:
                    sf.write(debug_dir / "last_window.wav", x, args.sr)

            speech, kept_sec = extract_speech_frames(x, args.sr, vad, energy_thr)

            if args.debug:
                if args.debug_keep > 0:
                    idx = ((win - 1) % args.debug_keep) + 1
                    sf.write(debug_dir / f"speech_{idx:02d}.wav", speech, args.sr)
                else:
                    sf.write(debug_dir / "last_speech.wav", speech, args.sr)

            if kept_sec < args.min_speech or len(speech) == 0:
                print(f"[win {win}] kept={kept_sec:.2f}s → SKIP")
                continue

            buf = io.BytesIO()
            sf.write(buf, speech, args.sr, format="WAV")
            q.put(buf.getvalue())
            print(f"[win {win}] kept={kept_sec:.2f}s → POSTED")
    except KeyboardInterrupt:
        print("\nStopping…")
    finally:
        q.put(None); q.join()
        print(f"Done. Transcript saved at: {out_path}")

if __name__ == "__main__":
    main()
