import os
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav

SAMPLE_RATE = 16000
CLIP_DURATION = 3   # seconds per clip
NUM_CLIPS = 10      # number of voice samples to record


def record_clip(duration=CLIP_DURATION, sr=SAMPLE_RATE):
    """Record a single audio clip and return as numpy array."""
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='float32')
    sd.wait()
    return audio.flatten()


def record_voice_samples(name, progress_callback=None):
    """
    Record NUM_CLIPS voice samples for a user and save them to ./data/voice/{name}/.
    progress_callback(i, total) is called after each recording so the UI can update.
    Returns the number of clips saved.
    """
    path = os.path.join("./data/voice", name)
    os.makedirs(path, exist_ok=True)

    saved = 0
    for i in range(NUM_CLIPS):
        if progress_callback:
            progress_callback(i, NUM_CLIPS)

        audio = record_clip()

        # Normalise to int16 for wav saving
        audio_int16 = (audio * 32767).astype(np.int16)
        filepath = os.path.join(path, f"{i}_{name}.wav")
        wav.write(filepath, SAMPLE_RATE, audio_int16)
        saved += 1

    if progress_callback:
        progress_callback(NUM_CLIPS, NUM_CLIPS)

    return saved
