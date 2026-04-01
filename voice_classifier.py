import os
import numpy as np
import pickle
from resemblyzer import VoiceEncoder, preprocess_wav
from pathlib import Path

ENCODER = None  # lazy-loaded so startup is fast


def _get_encoder():
    global ENCODER
    if ENCODER is None:
        ENCODER = VoiceEncoder()
    return ENCODER


def _load_clips(name):
    """Return list of preprocessed waveforms for a user."""
    path = os.path.join("data", "voice", name)
    clips = []
    for fname in sorted(os.listdir(path)):
        if fname.lower().endswith(".wav"):
            fpath = os.path.join(path, fname)
            try:
                wav_data = preprocess_wav(Path(fpath))
                clips.append(wav_data)
            except Exception as e:
                print(f"Warning: could not load {fpath}: {e}")
    return clips


def train_voice_classifier(name):
    """
    Build and save a mean voice embedding (d-vector) for the user.
    Saved to ./data/voice_classifiers/{name}_voice.pkl
    """
    classifiers_dir = os.path.join("data", "voice_classifiers")
    os.makedirs(classifiers_dir, exist_ok=True)

    encoder = _get_encoder()
    clips = _load_clips(name)

    if not clips:
        raise ValueError(f"No voice clips found for '{name}'. Please record voice samples first.")

    embeds = np.array([encoder.embed_utterance(c) for c in clips])
    mean_embed = embeds.mean(axis=0)

    out_path = os.path.join(classifiers_dir, f"{name}_voice.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(mean_embed, f)

    return out_path
