# ============================================================
# STEP 2: Feature Extraction (MFCC + Chroma + Mel-Spectrogram)
# Run: python step2_extract_features.py
# ============================================================

import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

DATASET_DIR  = "data/ravdess"
FEATURES_DIR = "data/features"
os.makedirs(FEATURES_DIR, exist_ok=True)

EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}


def parse_emotion(filename):
    parts = filename.replace(".wav", "").split("-")
    return EMOTION_MAP.get(parts[2], "unknown")


def extract_features(file_path, sample_rate=22050, n_mfcc=40):
    """
    Extracts 3 types of audio features:
    1. MFCC (Mel Frequency Cepstral Coefficients) - captures timbre
    2. Chroma      - captures pitch / harmony
    3. Mel-spectrogram - captures frequency energy over time
    """
    audio, sr = librosa.load(file_path, sr=sample_rate, duration=3.0)

    # Pad or trim to exactly 3 seconds
    target_length = sr * 3
    if len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)))
    else:
        audio = audio[:target_length]

    # 1. MFCC: shape (n_mfcc, time)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc.T, axis=0)   # (40,)
    mfcc_std  = np.std(mfcc.T, axis=0)    # (40,)

    # 2. Chroma: shape (12, time)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    chroma_mean = np.mean(chroma.T, axis=0)  # (12,)

    # 3. Mel-spectrogram: shape (128, time)
    mel = librosa.feature.melspectrogram(y=audio, sr=sr)
    mel_mean = np.mean(mel.T, axis=0)  # (128,)

    # Concatenate all → 220-dimensional feature vector
    features = np.concatenate([mfcc_mean, mfcc_std, chroma_mean, mel_mean])
    return features  # shape: (220,)


def augment_audio(audio, sr):
    """
    Data augmentation to avoid overfitting:
    - Time stretching (speed up/slow down)
    - Pitch shifting
    - Adding white noise
    Returns list of (augmented_audio, sr) tuples
    """
    augmented = []

    # Time stretch (0.9x and 1.1x speed)
    aug1 = librosa.effects.time_stretch(audio, rate=0.9)
    aug2 = librosa.effects.time_stretch(audio, rate=1.1)

    # Pitch shift (±2 semitones)
    aug3 = librosa.effects.pitch_shift(audio, sr=sr, n_steps=2)
    aug4 = librosa.effects.pitch_shift(audio, sr=sr, n_steps=-2)

    # White noise
    noise = np.random.randn(len(audio)) * 0.005
    aug5  = audio + noise

    augmented.extend([aug1, aug2, aug3, aug4, aug5])
    return augmented


def process_dataset(use_augmentation=True):
    wav_files = list(Path(DATASET_DIR).rglob("*.wav"))

    if not wav_files:
        print(f"❌ No .wav files found in {DATASET_DIR}")
        print("   Please run step1_download_data.py first and download the dataset.")
        return

    print(f"Found {len(wav_files)} audio files.")
    print("Extracting features (this takes ~5 minutes)...\n")

    X, y, file_names = [], [], []
    skipped = 0

    for file_path in tqdm(wav_files, desc="Processing"):
        emotion = parse_emotion(file_path.name)
        if emotion == "unknown":
            skipped += 1
            continue

        try:
            # Original file
            features = extract_features(str(file_path))
            X.append(features)
            y.append(EMOTION_TO_IDX[emotion])
            file_names.append(file_path.name)

            # Augmented versions (only for training later, marked with _aug)
            if use_augmentation:
                audio, sr = librosa.load(str(file_path), sr=22050, duration=3.0)
                target_length = sr * 3
                audio = np.pad(audio, (0, max(0, target_length - len(audio))))[:target_length]

                for i, aug_audio in enumerate(augment_audio(audio, sr)):
                    aug_len = sr * 3
                    if len(aug_audio) < aug_len:
                        aug_audio = np.pad(aug_audio, (0, aug_len - len(aug_audio)))
                    else:
                        aug_audio = aug_audio[:aug_len]

                    aug_feat = np.concatenate([
                        np.mean(librosa.feature.mfcc(y=aug_audio, sr=sr, n_mfcc=40).T, axis=0),
                        np.std(librosa.feature.mfcc(y=aug_audio, sr=sr, n_mfcc=40).T, axis=0),
                        np.mean(librosa.feature.chroma_stft(y=aug_audio, sr=sr).T, axis=0),
                        np.mean(librosa.feature.melspectrogram(y=aug_audio, sr=sr).T, axis=0),
                    ])
                    X.append(aug_feat)
                    y.append(EMOTION_TO_IDX[emotion])
                    file_names.append(f"{file_path.stem}_aug{i}.wav")

        except Exception as e:
            skipped += 1
            continue

    X = np.array(X)
    y = np.array(y)

    np.save(f"{FEATURES_DIR}/X_features.npy", X)
    np.save(f"{FEATURES_DIR}/y_labels.npy",   y)

    print(f"\n✅ Done!")
    print(f"   Feature matrix shape : {X.shape}")
    print(f"   Labels shape         : {y.shape}")
    print(f"   Skipped files        : {skipped}")
    print(f"\nSaved to: {os.path.abspath(FEATURES_DIR)}/")
    print("Next → run: python step3_train_model.py")


if __name__ == "__main__":
    process_dataset(use_augmentation=True)
