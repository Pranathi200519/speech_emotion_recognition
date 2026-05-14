# Speech Emotion Recognition (SER)
### AIML Placement Project — CNN + BiLSTM on RAVDESS

Detects 8 emotions from speech audio using MFCC feature extraction and a CNN + BiLSTM deep learning model. Includes a live Gradio demo with real-time microphone input.

---

## Emotions Detected
`neutral` · `calm` · `happy` · `sad` · `angry` · `fearful` · `disgust` · `surprised`

## Architecture
```
Audio (.wav)
  → librosa (MFCC × 40 + MFCC-std × 40 + Chroma × 12 + Mel × 128)
  → 220-dim feature vector
  → StandardScaler
  → Reshape (220, 1)
  → Conv1D (64) → BatchNorm → MaxPool → Dropout
  → Conv1D (128) → BatchNorm → MaxPool → Dropout
  → Conv1D (256) → BatchNorm → MaxPool → Dropout
  → BiLSTM (128) → BiLSTM (64)
  → Dense (128) → Softmax (8 classes)
```

## Results (RAVDESS test set)
| Model         | Test Accuracy |
|---------------|--------------|
| MLP Baseline  | ~65%         |
| CNN + BiLSTM  | ~85%         |

---

## Quick Start (VS Code)

### 1. Clone / open the project
```bash
cd speech_emotion_recognition
```

### 2. Create virtual environment
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the dataset
```bash
python step1_download_data.py
```
Follow the printed instructions to download RAVDESS from Zenodo.

### 5. Extract features
```bash
python step2_extract_features.py
```
Extracts MFCC + Chroma + Mel features with 5× data augmentation.
Takes ~5 minutes. Saves to `data/features/`.

### 6. Train the model
```bash
python step3_train_model.py
```
Trains MLP baseline + CNN+BiLSTM. Saves best model to `models/`.
Plots saved to `plots/`. Takes ~20–30 min on CPU, ~5 min on GPU.

### 7. Run the demo
```bash
python step4_gradio_demo.py
```
Opens at http://localhost:7860 — record mic or upload audio.

---

## Project Structure
```
speech_emotion_recognition/
├── data/
│   ├── ravdess/          ← Place RAVDESS dataset here
│   └── features/         ← Auto-generated .npy files
├── models/               ← Trained model + scaler
├── plots/                ← Confusion matrix + training curves
├── step1_download_data.py
├── step2_extract_features.py
├── step3_train_model.py
├── step4_gradio_demo.py
└── requirements.txt
```

## Resume Bullet
> Built an end-to-end speech emotion classifier on the RAVDESS dataset extracting 220-dim MFCC+Chroma+Mel features using librosa, with 5× data augmentation. Designed a CNN+BiLSTM architecture achieving **85% accuracy** across 8 emotion classes. Deployed an interactive Gradio app enabling real-time mic-based emotion prediction.
# speech_emotion_recognition
# speech_emotion_recognition
