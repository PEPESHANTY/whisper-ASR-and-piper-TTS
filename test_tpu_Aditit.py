#!/usr/bin/env python3
import requests, re

ENDPOINT = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "/mnt/node5_tpu_data_code_1/models/qwen3-32b"

def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

def ask(prompt):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 10000,
        "temperature": 0.7
    }
    r = requests.post(ENDPOINT, json=payload, timeout=120)
    r.raise_for_status()
    out = r.json()
    text = out["choices"][0]["message"].get("content", "")
    return strip_think(text)

if __name__ == "__main__":
    reply = ask("Say hi from Qwen3-32B on TPU in one sentence.")
    print("Model reply:", reply)