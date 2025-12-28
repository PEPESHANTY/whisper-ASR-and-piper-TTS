# one_file_realtime.py
# Reqs: pip install sounddevice soundfile numpy requests webrtcvad
import os, io, time, threading, queue, argparse, requests, numpy as np
from pathlib import Path
import sounddevice as sd, soundfile as sf, webrtcvad

# -------------------- helpers --------------------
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
    """Keep frames that pass VAD AND energy gate."""
    frame_len = int(sr * frame_ms / 1000)
    total = len(x_int16)
    keep = []
    kept_frames = 0
    i = 0
    while i + frame_len <= total:
        frame = x_int16[i:i + frame_len]
        rms = np.sqrt(np.mean(frame.astype(np.float32) ** 2))
        speech = vad.is_speech(to_pcm_bytes(frame), sr) and (rms >= energy_thr)
        if speech:
            keep.append(frame); kept_frames += 1
        i += frame_len
    if not keep:
        return np.zeros((0,), dtype=np.int16), 0.0
    y = np.concatenate(keep, axis=0)
    kept_sec = kept_frames * frame_ms / 1000.0
    return y, kept_sec

def build_form(task: str, lang: str | None,
               beams: int | None, temp: float | None,
               chunk_sec: float | None, stride_leading: float | None, stride_trailing: float | None,
               prompt: str | None = None):
    """Build form dict; include optional fields only if provided."""
    form = {"task": task, "return_timestamps": "false"}
    if lang is not None:
        form["language"] = lang
    if beams is not None:           form["num_beams"] = str(int(beams))
    if temp is not None:            form["temperature"] = str(float(temp))
    if chunk_sec is not None:       form["chunk_sec"] = str(float(chunk_sec))
    if stride_leading is not None:  form["stride_leading"] = str(float(stride_leading))
    if stride_trailing is not None: form["stride_trailing"] = str(float(stride_trailing))
    if prompt:                      form["prompt"] = prompt
    return form

def post_wav(endpoint: str, wav_bytes: bytes, form: dict) -> str:
    r = requests.post(
        endpoint,
        files={"file": ("chunk.wav", io.BytesIO(wav_bytes), "audio/wav")},
        data=form,
        timeout=None,
    )
    r.raise_for_status()
    j = r.json()
    return (j.get("text") or "").strip() if isinstance(j, dict) else str(j)

# -------------------- worker --------------------
def uploader_loop(q, out_path: Path, endpoint: str, lang_hint: str | None,
                  target_en: bool,
                  beams: int | None, temp: float | None,
                  chunk_sec: float | None, stride_leading: float | None, stride_trailing: float | None,
                  ctx_words: int | None = None):
    """
    If target_en=True -> task=translate (Whisper outputs English).
    Else -> task=transcribe (original language).
    Optionally pass decoding knobs to server if supported.
    """
    task = "translate" if target_en else "transcribe"
    context: list[str] = []  # rolling prompt (optional)
    while True:
        item = q.get()
        if item is None:
            q.task_done(); break
        try:
            prompt = " ".join(context[-ctx_words:]) if ctx_words else None
            form = build_form(task, lang_hint, beams, temp, chunk_sec, stride_leading, stride_trailing, prompt)
            txt = post_wav(endpoint, item, form)
            if txt:
                print(txt, flush=True)
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(txt + "\n")
                # keep a small rolling context to help continuity (if server supports 'prompt')
                if ctx_words:
                    context += txt.split()
                    if len(context) > ctx_words * 3:
                        del context[:-ctx_words*2]
        except Exception as e:
            print(f"[uploader] error: {e}")
        finally:
            q.task_done()

# -------------------- main --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:9000/transcribe",
                    help="FastAPI /transcribe URL")
    ap.add_argument("--sec", type=float, default=6.0, help="recording window length (s)")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--lang", choices=["", "en", "vi", "hi"], default="",
                    help="source language hint for Whisper ('' = auto)")
    # >>> core of your ask: set --target en to translate; omit/empty for plain ASR
    ap.add_argument("--target", choices=["", "en"], default="",
                    help="'' (empty) => transcribe in source language; 'en' => translate to English")
    # VAD / gating
    ap.add_argument("--vad_mode", type=int, choices=[0,1,2,3], default=1, help="WebRTC VAD aggressiveness (3 strictest)")
    ap.add_argument("--energy_mult", type=float, default=1.1, help="ambient * multiplier")
    ap.add_argument("--energy_floor", type=float, default=20.0, help="min RMS threshold")
    ap.add_argument("--min_speech", type=float, default=0.06, help="min kept seconds to upload")
    ap.add_argument("--device", default=None, help="input device index or name")
    # Debug files
    ap.add_argument("--debug", action="store_true", help="save debug WAVs under ./debug/")
    ap.add_argument("--debug_keep", type=int, default=0,
                    help="if >0, rotate window_N.wav & speech_N.wav (1..N). If 0, only last_* files.")
    # Optional decoding knobs (server may ignore if unsupported)
    ap.add_argument("--beams", type=int, default=None, help="num_beams for beam search (e.g., 4)")
    ap.add_argument("--temp", type=float, default=None, help="temperature (e.g., 0.0)")
    ap.add_argument("--chunk_sec", type=float, default=None, help="model chunk length (s), e.g., 18.0")
    ap.add_argument("--stride_leading", type=float, default=None, help="leading stride (s), e.g., 2.0")
    ap.add_argument("--stride_trailing", type=float, default=None, help="trailing stride (s), e.g., 1.0")
    ap.add_argument("--ctx_words", type=int, default=None, help="rolling prompt words to pass (if server supports 'prompt')")
    args = ap.parse_args()

    transcripts_dir = Path("transcripts"); ensure_dir(transcripts_dir)
    out_path = transcripts_dir / f"transcript_{int(time.time())}.txt"
    out_path.write_text("", encoding="utf-8")

    if args.device is not None:
        sd.default.device = (args.device, None)

    ambient = calibrate_ambient(args.sr, 1.0, args.device)
    energy_thr = max(args.energy_floor, ambient * args.energy_mult)
    target_en = (args.target == "en")
    lang_hint = args.lang if args.lang != "" else None

    print(f"[cfg] mode={'TRANSLATE→EN' if target_en else 'TRANSCRIBE'}  lang_hint={args.lang or 'auto'}")
    print(f"     vad_mode={args.vad_mode}  energy_thr≈{energy_thr:.1f}  min_speech={args.min_speech}s")
    if args.beams or args.temp or args.chunk_sec:
        print(f"     decode: beams={args.beams} temp={args.temp} chunk_sec={args.chunk_sec} "
              f"stride=({args.stride_leading},{args.stride_trailing}) ctx_words={args.ctx_words}")
    print(f"[run] {args.sec:.1f}s windows → {args.endpoint}\nTranscript: {out_path}\nCtrl+C to stop.\n")

    vad = webrtcvad.Vad(args.vad_mode)
    q = queue.Queue(maxsize=4)
    threading.Thread(target=uploader_loop,
                     args=(q, out_path, args.endpoint, lang_hint, target_en,
                           args.beams, args.temp, args.chunk_sec, args.stride_leading, args.stride_trailing,
                           args.ctx_words),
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

            # Debug save raw window
            if args.debug:
                if args.debug_keep > 0:
                    idx = ((win - 1) % args.debug_keep) + 1
                    sf.write(debug_dir / f"window_{idx:02d}.wav", x, args.sr)
                else:
                    sf.write(debug_dir / "last_window.wav", x, args.sr)

            # VAD + energy gate
            speech, kept_sec = extract_speech_frames(x, args.sr, vad, energy_thr)

            # Debug save speech-only
            if args.debug:
                if args.debug_keep > 0:
                    idx = ((win - 1) % args.debug_keep) + 1
                    sf.write(debug_dir / f"speech_{idx:02d}.wav", speech, args.sr)
                else:
                    sf.write(debug_dir / "last_speech.wav", speech, args.sr)

            if kept_sec < args.min_speech or len(speech) == 0:
                print(f"[win {win}] kept={kept_sec:.2f}s → SKIP")
                continue

            # encode to WAV in-memory and enqueue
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
