# moonshine_en_cli.py
import numpy as np, soundfile as sf
import keras_hub as kh
import keras as keras

# Load Moonshine (English tiny) with its preprocessor attached
asr = kh.models.MoonshineAudioToText.from_preset("moonshine_tiny_en")
sr = 16000  # Moonshine expects 16 kHz (the preprocessor will handle features)

def load_audio(path, target_sr=16000):
    audio, file_sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if file_sr != target_sr:
        # lightweight resample via keras ops (or use librosa if you prefer)
        import librosa
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=target_sr)
    # shape: (batch, samples, 1)
    return np.expand_dims(audio.astype("float32"), axis=(0, 2))

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python moonshine_en_cli.py <audio.wav>")
        raise SystemExit(1)

    x = load_audio(sys.argv[1], target_sr=sr)
    # KerasHub Moonshine accepts dict with "audio" key
    out = asr.generate({"audio": keras.ops.convert_to_tensor(x)}, strip_prompt=True)
    # .generate can return list/array of strings depending on backend
    print(out[0] if isinstance(out, (list, tuple)) else out)
    