#!/usr/bin/env python3
import argparse, os, re, time
import requests

def parse_args():
    p = argparse.ArgumentParser(description="Batch TTS via Piper HTTP API")
    p.add_argument("--api", default="http://127.0.0.1:5000/tts",
                   help="TTS endpoint URL")
    p.add_argument("--input", required=True,
                   help="Path to input .txt file (one utterance per line)")
    p.add_argument("--out", required=True,
                   help="Output directory for WAV files")
    p.add_argument("--default-lang", default="vi", choices=["en","vi"],
                   help="Default language if line is not tagged with [en] or [vi]")
    p.add_argument("--start-index", type=int, default=1,
                   help="Start numbering from this index")
    p.add_argument("--pad", type=int, default=3,
                   help="Zero-padding width (e.g., 3 -> 001.wav)")
    p.add_argument("--prefix", default="clip",
                   help="Filename prefix (e.g., clip_001.wav)")
    p.add_argument("--retry", type=int, default=3,
                   help="Retries per line on failure")
    return p.parse_args()

TAG_RE = re.compile(r"^\s*\[(en|vi)\]\s*", re.IGNORECASE)

def detect_lang_and_text(line:str, default_lang:str):
    m = TAG_RE.match(line)
    if m:
        lang = m.group(1).lower()
        text = line[m.end():].strip()
    else:
        lang = default_lang
        text = line.strip()
    return lang, text

def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    with open(args.input, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]

    idx = args.start_index
    for raw in lines:
        if not raw.strip():
            continue  # skip empty lines

        lang, text = detect_lang_and_text(raw, args.default_lang)
        outfile = os.path.join(args.out, f"{args.prefix}_{str(idx).zfill(args.pad)}.wav")

        payload = {"text": text, "lang": lang}
        attempt = 0
        while True:
            attempt += 1
            try:
                r = requests.post(args.api, json=payload, timeout=300)
                if r.status_code != 200 or r.headers.get("Content-Type","").lower() != "audio/wav":
                    raise RuntimeError(f"API error {r.status_code}: {r.text[:300]}")
                with open(outfile, "wb") as w:
                    w.write(r.content)
                print(f"[OK] {outfile}  ({lang})")
                break
            except Exception as e:
                if attempt >= args.retry:
                    print(f"[FAIL] idx={idx} lang={lang}: {e}")
                    break
                wait = 1.5 * attempt
                print(f"[RETRY {attempt}/{args.retry}] idx={idx}: {e} -> waiting {wait:.1f}s")
                time.sleep(wait)

        idx += 1

if __name__ == "__main__":
    main()
