# ============================================================
# STEP 1: Download & Explore RAVDESS Dataset
# Run this file first: python step1_download_data.py
# ============================================================

import os
import urllib.request
import zipfile
from pathlib import Path

DATASET_DIR = "data/ravdess"


def parse_emotion(filename):
    """
    RAVDESS filename format:
    03-01-06-01-02-01-12.wav
    Modality-Vocal-Emotion-Intensity-Statement-Repetition-Actor

    Emotion codes:
    01=neutral, 02=calm, 03=happy, 04=sad,
    05=angry, 06=fearful, 07=disgust, 08=surprised
    """
    emotion_map = {
        "01": "neutral",
        "02": "calm",
        "03": "happy",
        "04": "sad",
        "05": "angry",
        "06": "fearful",
        "07": "disgust",
        "08": "surprised",
    }
    parts = filename.replace(".wav", "").split("-")
    return emotion_map.get(parts[2], "unknown")


def download_ravdess():
    os.makedirs(DATASET_DIR, exist_ok=True)

    print("=" * 60)
    print("RAVDESS Dataset Download Instructions")
    print("=" * 60)
    print()
    print("1. Go to: https://zenodo.org/record/1188976")
    print("2. Download: Audio_Speech_Actors_01-24.zip (~215 MB)")
    print(f"3. Extract it into: {os.path.abspath(DATASET_DIR)}/")
    print()
    print("Expected folder structure after extraction:")
    print(f"  {DATASET_DIR}/")
    print("    Actor_01/")
    print("      03-01-01-01-01-01-01.wav")
    print("      ...")
    print("    Actor_02/")
    print("      ...")
    print()
    print("After placing the files, run: python step2_extract_features.py")
    print()

    # Check if already downloaded
    actor_dirs = list(Path(DATASET_DIR).glob("Actor_*"))
    if actor_dirs:
        wav_files = list(Path(DATASET_DIR).rglob("*.wav"))
        print(f"✅ Found {len(actor_dirs)} actor folders, {len(wav_files)} audio files.")
        print()
        print("Emotion distribution:")
        from collections import Counter
        emotions = [parse_emotion(f.name) for f in wav_files]
        for emotion, count in sorted(Counter(emotions).items()):
            print(f"  {emotion:12s}: {count} samples")
    else:
        print("⚠️  Dataset not found yet. Please download it first.")


if __name__ == "__main__":
    download_ravdess()
