import os
import numpy as np
import scipy.io.wavfile as wav
import pickle
from resemblyzer import VoiceEncoder, preprocess_wav
from pathlib import Path

ENCODER = None  # lazy-loaded so import is fast


def _get_encoder():
    global ENCODER
    if ENCODER is None:
        ENCODER = VoiceEncoder()
    return ENCODER


def _load_clips(name):
    """Return list of preprocessed waveforms for a user."""
    path = os.path.join("./data/voice", name)
    clips = []
    for fname in sorted(os.listdir(path)):
        if fname.endswith(".wav"):
            fpath = os.path.join(path, fname)
            wav_data = preprocess_wav(Path(fpath))
            clips.append(wav_data)
    return clips


def train_voice_classifier(name):
    """
    Build and save a mean voice embedding (d-vector) for the user.
    Saved to ./data/voice_classifiers/{name}_voice.pkl
    """
    os.makedirs("./data/voice_classifiers", exist_ok=True)
    encoder = _get_encoder()
    clips = _load_clips(name)
    if not clips:
        raise ValueError(f"No voice clips found for {name}")

    embeds = np.array([encoder.embed_utterance(c) for c in clips])
    mean_embed = embeds.mean(axis=0)

    out_path = f"./data/voice_classifiers/{name}_voice.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(mean_embed, f)

    return out_path
