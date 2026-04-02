import os
from pathlib import Path
from resemblyzer import preprocess_wav, VoiceEncoder

name = "shibu"
fpath = os.path.join("data", "voice", name, "0_shibu.wav")
if os.path.exists(fpath):
    print(f"Testing {fpath}...")
    try:
        from resemblyzer import VoiceEncoder
        encoder = VoiceEncoder()
        wav_data = preprocess_wav(Path(fpath))
        print("Preprocess success!")
        embed = encoder.embed_utterance(wav_data)
        print("Embedding success!")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
else:
    print(f"File {fpath} not found.")
