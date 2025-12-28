# app.py  (fixed)
import io, os, time, threading, queue, requests, numpy as np
from pathlib import Path
import streamlit as st
import sounddevice as sd
import soundfile as sf
import webrtcvad

# ---------------- helpers ----------------
def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

def build_form(task: str, lang: str | None,
               beams: int | None, temp: float | None,
               chunk_sec: float | None, stride_leading: float | None, stride_trailing: float | None,
               prompt: str | None = None):
    form = {"task": task, "return_timestamps": "false"}
    if lang is not None:           form["language"] = lang
    if beams is not None:          form["num_beams"] = str(int(beams))
    if temp is not None:           form["temperature"] = str(float(temp))
    if chunk_sec is not None:      form["chunk_sec"] = str(float(chunk_sec))
    if stride_leading is not None: form["stride_leading"] = str(float(stride_leading))
    if stride_trailing is not None:form["stride_trailing"] = str(float(stride_trailing))
    if prompt:                     form["prompt"] = prompt
    return form

def post_audio(endpoint: str, file_bytes: bytes, filename: str, mimetype: str, form: dict) -> str:
    r = requests.post(
        endpoint,
        files={"file": (filename, io.BytesIO(file_bytes), mimetype)},
        data=form,
        timeout=None,
    )
    r.raise_for_status()
    j = r.json()
    return (j.get("text") or "").strip() if isinstance(j, dict) else str(j)

def calibrate_ambient(sr: int, seconds: float, device):
    if device is not None:
        sd.default.device = (device, None)
    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="int16")
    sd.wait()
    x = audio.astype(np.float32).ravel()
    rms = float(np.sqrt(np.mean(x * x)) + 1e-6)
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

def wav_bytes_from_array(x_int16: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, x_int16, sr, format="WAV")
    return buf.getvalue()

# -------------- realtime worker (NO Streamlit calls here) --------------
def realtime_worker(stop_evt: threading.Event, msg_q: "queue.Queue[str]", cfg: dict):
    endpoint = cfg["endpoint"]; sec = cfg["sec"]; sr = cfg["sr"]
    lang = cfg["lang_hint"]; target_en = cfg["target_en"]
    vad_mode = cfg["vad_mode"]; energy_mult = cfg["energy_mult"]; energy_floor = cfg["energy_floor"]
    min_speech = cfg["min_speech"]; beams = cfg["beams"]; temp = cfg["temp"]
    chunk_sec = cfg["chunk_sec"]; stride_leading = cfg["stride_leading"]; stride_trailing = cfg["stride_trailing"]
    ctx_words = cfg["ctx_words"]; device = cfg["device"]; transcript_path = cfg["transcript_path"]

    if device is not None:
        sd.default.device = (device, None)

    ambient = calibrate_ambient(sr, 1.0, device)
    energy_thr = max(energy_floor, ambient * energy_mult)

    vad = webrtcvad.Vad(vad_mode)
    task = "translate" if target_en else "transcribe"
    context: list[str] = []

    msg_q.put(f"[start] {'TRANSLATE→EN' if target_en else 'TRANSCRIBE'} | lang={lang or 'auto'} "
              f"| vad={vad_mode} | thr≈{energy_thr:.1f}")

    try:
        while not stop_evt.is_set():
            audio = sd.rec(int(sec * sr), samplerate=sr, channels=1, dtype="int16")
            sd.wait()
            x = audio.reshape(-1)

            speech, kept_sec = extract_speech_frames(x, sr, vad, energy_thr)
            if kept_sec < min_speech or len(speech) == 0:
                msg_q.put(f"[skip] kept={kept_sec:.2f}s")
                continue

            prompt = " ".join(context[-ctx_words:]) if ctx_words else None
            form = build_form(task, lang, beams, temp, chunk_sec, stride_leading, stride_trailing, prompt)
            txt = post_audio(endpoint, wav_bytes_from_array(speech, sr), "chunk.wav", "audio/wav", form)
            if txt:
                msg_q.put(txt)
                with open(transcript_path, "a", encoding="utf-8") as f:
                    f.write(txt + "\n")
                if ctx_words:
                    context += txt.split()
                    if len(context) > ctx_words * 3:
                        del context[:-ctx_words*2]
    except Exception as e:
        msg_q.put(f"[error] {e}")
    finally:
        msg_q.put("[done]")

# =============== STREAMLIT UI ===============
st.set_page_config(page_title="Whisper JAX (TPU) Realtime + Batch", layout="wide")
st.title("🎤 Whisper JAX (TPU) — Realtime & File Transcription")

# ---- Sidebar controls ----
st.sidebar.header("Server")
endpoint = st.sidebar.text_input("Endpoint URL", value="http://127.0.0.1:7860/transcribe")

st.sidebar.header("Mode & Languages")
lang_map = {"Auto": "", "English (en)": "en", "Vietnamese (vi)": "vi", "Hindi (hi)": "hi"}
lang_choice = st.sidebar.selectbox("Source language hint", list(lang_map.keys()), index=0)
lang_hint = lang_map[lang_choice]
target_en = st.sidebar.checkbox("Translate to English (Whisper)", value=False)

st.sidebar.header("Realtime Capture")
sec = st.sidebar.slider("Chunk length (sec)", 3.0, 12.0, 6.0, 0.5)
sr = st.sidebar.selectbox("Sample rate", [16000, 22050, 44100], index=0)
vad_mode = st.sidebar.slider("VAD aggressiveness (0=loose, 3=strict)", 0, 3, 1)
energy_mult = st.sidebar.number_input("Energy multiplier × ambient", 0.5, 5.0, 1.1, 0.1)
energy_floor = st.sidebar.number_input("Energy floor (RMS int16)", 0.0, 1000.0, 20.0, 1.0)
min_speech = st.sidebar.number_input("Min kept speech to send (sec)", 0.0, 2.0, 0.06, 0.01)

st.sidebar.header("Decoding (optional)")
beams = st.sidebar.number_input("num_beams (0=omit)", value=0, step=1, min_value=0)
temp  = st.sidebar.number_input("temperature (0=omit)", value=0.0, step=0.1, min_value=0.0)
chunk_sec = st.sidebar.number_input("chunk_sec (0=omit)", value=0.0, step=1.0)
stride_leading = st.sidebar.number_input("stride_leading (s, 0=omit)", value=0.0, step=0.5)
stride_trailing= st.sidebar.number_input("stride_trailing (s, 0=omit)", value=0.0, step=0.5)
ctx_words = st.sidebar.number_input("ctx_words (prompt, 0=off)", value=0, step=5, min_value=0)

st.sidebar.header("Audio Input")
device_text = st.sidebar.text_input("Input device (index or name)", value="")
device = device_text if device_text.strip() else None

# sanitize optional knobs
beams_opt = None if beams <= 0 else int(beams)
temp_opt = None if temp == 0.0 else float(temp)
chunk_sec_opt = None if chunk_sec <= 0 else float(chunk_sec)
stride_leading_opt = None if stride_leading <= 0 else float(stride_leading)
stride_trailing_opt = None if stride_trailing <= 0 else float(stride_trailing)
ctx_words_opt = None if ctx_words <= 0 else int(ctx_words)

# ---- Session state init (done in main thread) ----
if "stream_thread" not in st.session_state: st.session_state.stream_thread = None
if "stop_evt" not in st.session_state: st.session_state.stop_evt = None
if "live_lines" not in st.session_state: st.session_state.live_lines = []
if "live_file" not in st.session_state: st.session_state.live_file = None
if "auto_refresh" not in st.session_state: st.session_state.auto_refresh = True
if "live_msg_q" not in st.session_state: st.session_state.live_msg_q = queue.Queue()

transcripts_dir = Path("transcripts"); ensure_dir(transcripts_dir)

# ------------- Tabs -------------
tab1, tab2, tab3 = st.tabs(["📤 Upload file", "🎙️ Record once", "⚡ Realtime mic"])

# ====== Upload file ======
with tab1:
    st.subheader("Upload audio and transcribe / translate")
    up = st.file_uploader("Audio file (.wav, .mp3, .m4a, .ogg)", type=["wav", "mp3", "m4a", "ogg"])
    do_translate = st.checkbox("Translate to English", value=False)
    lang_hint_up = st.selectbox("Source language hint (upload)", list(lang_map.keys()), index=0)
    lang_up = lang_map[lang_hint_up]
    if st.button("Run on uploaded file", use_container_width=True, disabled=up is None):
        if up is not None:
            data_bytes = up.read()
            task = "translate" if do_translate else "transcribe"
            form = build_form(task, lang_up, beams_opt, temp_opt, chunk_sec_opt,
                            stride_leading_opt, stride_trailing_opt, None)
            ext = (up.name.split(".")[-1] or "").lower()
            mt = "audio/wav" if ext in ("wav", "wave") else "audio/mpeg"
            with st.spinner("Transcribing..."):
                try:
                    text = post_audio(endpoint, data_bytes, up.name, mt, form)
                    st.success("Done!")
                    st.text_area("Transcript", value=text, height=250)
                    out_path = transcripts_dir / f"upload_{int(time.time())}.txt"
                    out_path.write_text(text, encoding="utf-8")
                    st.caption(f"Saved: {out_path}")
                except Exception as e:
                    st.error(str(e))

# ====== Record once ======
with tab2:
    st.subheader("Record once and transcribe")
    r_sec = st.number_input("Seconds to record", 1.0, 60.0, 8.0, 0.5)
    r_sr = st.selectbox("Sample rate", [16000, 22050, 44100], index=0, key="rec_sr")
    r_lang = st.selectbox("Source language hint (record)", list(lang_map.keys()), index=1, key="rec_lang")
    r_translate = st.checkbox("Translate to English (Whisper)", value=False, key="rec_tr")
    r_device_text = st.text_input("Input device (index or name, optional)", value="", key="rec_dev")
    col1, col2 = st.columns(2)

    def record_once(seconds, sr, device):
        if device is not None:
            sd.default.device = (device, None)
        st.toast(f"Recording {seconds}s @ {sr} Hz…", icon="🎙️")
        audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="int16")
        sd.wait()
        return wav_bytes_from_array(audio.reshape(-1), sr)

    with col1:
        if st.button("Record", use_container_width=True):
            try:
                dev = r_device_text if r_device_text.strip() else None
                wav_b = record_once(r_sec, r_sr, dev)
                st.audio(wav_b, format="audio/wav")
                st.session_state["last_record"] = wav_b
                st.success("Recorded.")
            except Exception as e:
                st.error(str(e))
    with col2:
        if st.button("Transcribe Recorded Audio", use_container_width=True,
                     disabled=("last_record" not in st.session_state)):
            try:
                task = "translate" if r_translate else "transcribe"
                form = build_form(task, lang_map[r_lang], beams_opt, temp_opt, chunk_sec_opt,
                                  stride_leading_opt, stride_trailing_opt, None)
                text = post_audio(endpoint, st.session_state["last_record"], "record.wav", "audio/wav", form)
                st.text_area("Transcript", value=text, height=250)
                out_path = transcripts_dir / f"record_{int(time.time())}.txt"
                out_path.write_text(text, encoding="utf-8")
                st.caption(f"Saved: {out_path}")
            except Exception as e:
                st.error(str(e))

# ====== Realtime mic ======
with tab3:
    st.subheader("Realtime microphone streaming")

    if st.session_state.live_file is None:
        st.session_state.live_file = transcripts_dir / f"realtime_{int(time.time())}.txt"
        st.session_state.live_file.write_text("", encoding="utf-8")

    status = st.empty()
    live_box = st.empty()
    colS, colT, colR = st.columns(3)

    def start_stream():
        if st.session_state.stream_thread is not None:
            return
        st.session_state.live_lines = []
        st.session_state.live_msg_q = queue.Queue()
        stop_evt = threading.Event()
        st.session_state.stop_evt = stop_evt

        cfg = dict(
            endpoint=endpoint, sec=sec, sr=sr,
            lang_hint=(lang_hint if lang_hint != "" else None),
            target_en=bool(target_en),
            vad_mode=int(vad_mode),
            energy_mult=float(energy_mult),
            energy_floor=float(energy_floor),
            min_speech=float(min_speech),
            beams=beams_opt, temp=temp_opt,
            chunk_sec=chunk_sec_opt,
            stride_leading=stride_leading_opt,
            stride_trailing=stride_trailing_opt,
            ctx_words=ctx_words_opt,
            device=(device if device not in ("", None) else None),
            transcript_path=str(st.session_state.live_file),
        )
        th = threading.Thread(target=realtime_worker,
                              args=(stop_evt, st.session_state.live_msg_q, cfg),
                              daemon=True)
        st.session_state.stream_thread = th
        th.start()

    def stop_stream():
        if st.session_state.stop_evt:
            st.session_state.stop_evt.set()

    with colS:
        if st.button("Start Streaming", use_container_width=True):
            start_stream()
    with colT:
        if st.button("Stop Streaming", use_container_width=True,
                     disabled=(st.session_state.stream_thread is None)):
            stop_stream()
    with colR:
        st.session_state.auto_refresh = st.checkbox("Auto-refresh live view",
                                                    value=st.session_state.auto_refresh)

    # drain worker queue into live_lines
    msgs = []
    qmsg = st.session_state.live_msg_q
    while qmsg is not None and not qmsg.empty():
        msgs.append(qmsg.get_nowait())
    if msgs:
        st.session_state.live_lines.extend(msgs)

    if st.session_state.stream_thread:
        status.info(f"Streaming → writing to: {st.session_state.live_file}")
    else:
        status.warning("Not streaming.")

    if st.session_state.live_lines:
        live_box.text_area("Live transcript", value="\n".join(st.session_state.live_lines[-200:]), height=300)

    # auto refresh while streaming
    if st.session_state.auto_refresh and st.session_state.stream_thread:
        time.sleep(1.0)
        st.rerun()
