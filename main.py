import queue
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import mlx_whisper
import numpy as np
from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
from mlx_whisper.transcribe import ModelHolder
import sounddevice as sd
from pynput import keyboard

MODEL = "mlx-community/whisper-large-v3-turbo"

LANGUAGES = ["hi", "en"]

PROMPTS = {
    "hi": "हाँ, मैं कल office जा रहा हूँ, फिर meeting के बाद call करता हूँ।",
    "en": None,
}

HOTKEY = keyboard.Key.alt_r

SAVE_RECORDINGS = True

SAMPLE_RATE = 16_000
MIN_SECONDS = 0.3
HERE = Path(__file__).parent
REC_DIR = HERE / "recordings"


def sound(name: str) -> None:
    subprocess.Popen(["afplay", f"/System/Library/Sounds/{name}.aiff"])


def paste(text: str) -> None:
    """Put text on the clipboard, press Cmd+V, then restore the old clipboard."""
    old = subprocess.run(["pbpaste"], capture_output=True).stdout
    subprocess.run(["pbcopy"], input=text.encode())
    kb = keyboard.Controller()
    with kb.pressed(keyboard.Key.cmd):
        kb.press("v")
        kb.release("v")
    time.sleep(0.2)
    subprocess.run(["pbcopy"], input=old)


def save(audio: np.ndarray, text: str) -> None:
    REC_DIR.mkdir(exist_ok=True)
    stem = REC_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    with wave.open(f"{stem}.wav", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((audio * 32767).astype(np.int16).tobytes())
    Path(f"{stem}.txt").write_text(text + "\n", encoding="utf-8")


def detect_language(audio: np.ndarray) -> str:
    """Pick the most likely language among LANGUAGES."""
    if len(LANGUAGES) == 1:
        return LANGUAGES[0]
    model = ModelHolder.get_model(MODEL, mx.float16)
    mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels, padding=N_SAMPLES)
    mel = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
    _, probs = model.detect_language(mel)
    return max(LANGUAGES, key=lambda lang: probs.get(lang, 0))


def transcribe(audio: np.ndarray) -> str:
    lang = detect_language(audio)
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=MODEL,
        language=lang,
        initial_prompt=PROMPTS.get(lang),
        condition_on_previous_text=False,
        verbose=None,
    )
    return result["text"].strip()


class Dictation:
    def __init__(self) -> None:
        self.recording = False
        self.chunks: list[np.ndarray] = []
        self.jobs: queue.Queue[np.ndarray] = queue.Queue()
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            callback=self._on_audio,
        )

    def _on_audio(self, data, frames, t, status) -> None:
        if self.recording:
            self.chunks.append(data[:, 0].copy())

    def on_press(self, key) -> None:
        if key == HOTKEY and not self.recording:
            self.chunks = []
            self.recording = True
            sound("Tink")
            print("● listening…", end="\r", flush=True)

    def on_release(self, key) -> None:
        if key == HOTKEY and self.recording:
            self.recording = False
            if self.chunks:
                audio = np.concatenate(self.chunks)
                if len(audio) >= MIN_SECONDS * SAMPLE_RATE:
                    self.jobs.put(audio)
                    return
            print("  (too short)     ")

    def worker(self) -> None:
        while True:
            audio = self.jobs.get()
            print("… transcribing    ", end="\r", flush=True)
            start = time.time()
            text = transcribe(audio)
            if not text:
                print("  (heard nothing) ")
                continue
            print(f"✓ {text}   [{time.time() - start:.1f}s]")
            paste(text + " ")
            sound("Pop")
            if SAVE_RECORDINGS:
                save(audio, text)

    def run(self) -> None:
        print(f"Loading {MODEL} (first run downloads it)…")
        transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
        threading.Thread(target=self.worker, daemon=True).start()
        self.stream.start()
        print("Ready. Hold Right Option ⌥ and speak. Ctrl+C to quit.\n")
        with keyboard.Listener(on_press=self.on_press,
                               on_release=self.on_release) as listener:
            listener.join()


if __name__ == "__main__":
    try:
        Dictation().run()
    except KeyboardInterrupt:
        sys.exit(0)
