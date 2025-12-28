# realtime_transcribe_save.py
# pip install sounddevice soundfile numpy requests
import io, time, requests, numpy as np, sounddevice as sd, soundfile as sf
from pathlib import Path

ENDPOINT = "http://127.0.0.1:7860/transcribe"   # your TPU tunnel
RATE = 16000
CHUNK_SEC = 2.5
OVERLAP_SEC = 0.5
TASK = "transcribe"   # or "translate"
LANG = ""

# >>> change this if you want a custom path
OUT_PATH = Path.cwd() / f"realtime_transcript_{int(time.time())}.txt"

def post_chunk(b):
    r = requests.post(
        ENDPOINT,
        files={"file": ("chunk.wav", b, "audio/wav")},
        data={"task": TASK, "language": LANG, "return_timestamps": "false"},
        timeout=None,
    )
    r.raise_for_status()
    return r.json().get("text", "").strip()

def dedup(prev_tail_words, text, keep=12):
    words = text.split()
    k = min(len(prev_tail_words), len(words))
    cut = 0
    for i in range(k, 0, -1):
        if words[:i] == prev_tail_words[-i:]:
            cut = i; break
    new_words = words[cut:]
    tail = (prev_tail_words + new_words)[-keep:]
    return " ".join(new_words), tail

def main():
    print(f"🎙️  Speak… (Ctrl+C to stop)  Saving to: {OUT_PATH}")
    prev_tail_audio = np.zeros((int(OVERLAP_SEC*RATE), 1), dtype=np.int16)
    prev_tail_words = []
    OUT_PATH.write_text("")  # create/clear file

    try:
        while True:
            new = sd.rec(int(CHUNK_SEC*RATE), samplerate=RATE, channels=1, dtype="int16")
            sd.wait()

            send = np.concatenate([prev_tail_audio, new], axis=0)
            prev_tail_audio = new[-int(OVERLAP_SEC*RATE):]

            buf = io.BytesIO()
            sf.write(buf, send, RATE, format="WAV")
            buf.seek(0)

            text = post_chunk(buf)
            out, prev_tail_words = dedup(prev_tail_words, text)
            if out:
                print(out, flush=True)
                with OUT_PATH.open("a", encoding="utf-8") as f:
                    f.write(out + "\n")
    except KeyboardInterrupt:
        print(f"\nStopped. Transcript saved at: {OUT_PATH}")

if __name__ == "__main__":
    main()
