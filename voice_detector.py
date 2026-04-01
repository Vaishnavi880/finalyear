import os
import pickle
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
from pathlib import Path
from resemblyzer import VoiceEncoder, preprocess_wav
import tempfile

SAMPLE_RATE = 16000
RECORD_SECONDS = 4
THRESHOLD = 0.72   # cosine similarity (0–1); raise to make stricter

ENCODER = None


def _get_encoder():
    global ENCODER
    if ENCODER is None:
        ENCODER = VoiceEncoder()
    return ENCODER


def _record_live(duration=RECORD_SECONDS, sr=SAMPLE_RATE):
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='float32')
    sd.wait()
    return audio.flatten()


def _cosine_similarity(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def voice_profile_exists(name):
    path = os.path.join("data", "voice_classifiers", f"{name}_voice.pkl")
    return os.path.exists(path)


def recognize_voice(name):
    """
    Record audio from mic and compare to stored voice profile for `name`.
    Returns (matched: bool, confidence: float 0–100).
    """
    profile_path = os.path.join("data", "voice_classifiers", f"{name}_voice.pkl")
    if not os.path.exists(profile_path):
        return False, 0.0

    with open(profile_path, "rb") as f:
        stored_embed = pickle.load(f)

    encoder = _get_encoder()
    audio = _record_live()

    # Clamp before saving
    audio = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio * 32767).astype(np.int16)

    # Write to a named temp file (delete=False so Windows can open it twice)
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".wav")
    try:
        os.close(tmp_fd)
        wav.write(tmp_path, SAMPLE_RATE, audio_int16)
        wav_data = preprocess_wav(Path(tmp_path))
        live_embed = encoder.embed_utterance(wav_data)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    similarity = _cosine_similarity(stored_embed, live_embed)
    confidence = round(similarity * 100, 1)
    matched = similarity >= THRESHOLD

    return matched, confidence
