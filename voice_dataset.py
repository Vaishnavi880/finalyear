import os
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav

SAMPLE_RATE = 16000
CLIP_DURATION = 3   # seconds per clip
NUM_CLIPS = 10      # number of voice samples to record


def record_clip(duration=CLIP_DURATION, sr=SAMPLE_RATE):
    """Record a single audio clip and return as float32 numpy array."""
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='float32')
    sd.wait()
    return audio.flatten()


def record_voice_samples(name, progress_callback=None):
    """
    Record NUM_CLIPS voice samples for a user and save to ./data/voice/{name}/.
    progress_callback(i, total) is called before each recording (safe to call
    from a background thread — the GUI must use .after() to update widgets).
    Returns the number of clips saved.
    """
    path = os.path.join("data", "voice", name)
    os.makedirs(path, exist_ok=True)

    saved = 0
    for i in range(NUM_CLIPS):
        if progress_callback:
            progress_callback(i, NUM_CLIPS)

        audio = record_clip()

        # Clamp to [-1, 1] before converting to int16
        audio = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio * 32767).astype(np.int16)

        filepath = os.path.join(path, f"{i}_{name}.wav")
        wav.write(filepath, SAMPLE_RATE, audio_int16)
        saved += 1

    if progress_callback:
        progress_callback(NUM_CLIPS, NUM_CLIPS)

    return saved
