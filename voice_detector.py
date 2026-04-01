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
THRESHOLD = 0.72   # cosine similarity threshold (0-1); tune if needed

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
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def voice_profile_exists(name):
    return os.path.exists(f"./data/voice_classifiers/{name}_voice.pkl")


def recognize_voice(name):
    """
    Record audio from mic and compare to stored voice profile for `name`.
    Returns (matched: bool, confidence: float 0-100)
    """
    profile_path = f"./data/voice_classifiers/{name}_voice.pkl"
    if not os.path.exists(profile_path):
        return False, 0.0

    with open(profile_path, "rb") as f:
        stored_embed = pickle.load(f)

    encoder = _get_encoder()

    # Record live audio
    audio = _record_live()

    # Save to temp file so resemblyzer can preprocess it properly
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    audio_int16 = (audio * 32767).astype(np.int16)
    wav.write(tmp_path, SAMPLE_RATE, audio_int16)

    try:
        wav_data = preprocess_wav(Path(tmp_path))
        live_embed = encoder.embed_utterance(wav_data)
    finally:
        os.unlink(tmp_path)

    similarity = _cosine_similarity(stored_embed, live_embed)
    confidence = round(similarity * 100, 1)
    matched = similarity >= THRESHOLD

    return matched, confidence
