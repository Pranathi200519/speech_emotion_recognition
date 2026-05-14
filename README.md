# 🎙️ Speech Emotion Recognition using CNN + BiLSTM

An advanced AIML project that detects human emotions from speech audio using Deep Learning and Audio Signal Processing techniques.

This system analyzes voice recordings and predicts emotions such as:

- 😐 Neutral
- 😌 Calm
- 😄 Happy
- 😢 Sad
- 😡 Angry
- 😨 Fearful
- 🤢 Disgust
- 😲 Surprised

The project includes:

- Real-time microphone input
- Audio upload support
- CNN + BiLSTM deep learning architecture
- MFCC + Chroma + Mel-Spectrogram features
- Interactive Gradio web interface
- Emotion probability visualization
- Waveform and spectrogram analysis

---

# 🚀 Demo Output

## Emotion Prediction Interface

<img width="731" height="320" alt="Screenshot 2026-05-14 223536" src="https://github.com/user-attachments/assets/a36fa805-57e3-4b7d-a86e-7641fd220817" />


---

# 📌 Features

✅ Real-time Speech Emotion Recognition  
✅ Deep Learning based CNN + BiLSTM model  
✅ Audio feature engineering using Librosa  
✅ Live microphone recording support  
✅ Audio upload support (`.wav`, `.mp3`, `.ogg`)  
✅ Emotion confidence visualization  
✅ Waveform and Mel Spectrogram plotting  
✅ Data augmentation for better generalization  
✅ Clean and modern Gradio UI

---

# 🧠 Model Architecture

```text
Audio Input
   ↓
Feature Extraction
(MFCC + Chroma + Mel Spectrogram)
   ↓
Feature Vector (220 dimensions)
   ↓
Conv1D Layers
   ↓
Bidirectional LSTM Layers
   ↓
Dense Layers
   ↓
Softmax Output
   ↓
Emotion Prediction
```

---

# 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow / Keras |
| Audio Processing | Librosa |
| Machine Learning | Scikit-learn |
| Data Handling | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| UI Framework | Gradio |

---

# 📂 Project Structure

```text
speech_emotion_recognition/
│
├── step1_download_data.py
├── step2_extract_features.py
├── step3_train_model.py
├── step4_gradio_demo.py
│
├── data/
│   ├── ravdess/
│   └── features/
│
├── models/
│   ├── CNN_BiLSTM.h5
│   └── scaler.pkl
│
├── plots/
│
├── screenshots/
│   └── output.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 📊 Dataset

## RAVDESS Dataset

The project uses the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset.

Dataset contains:
- 24 professional actors
- 8 emotions
- 1440 speech recordings

### Emotions

| Emotion | Label |
|---|---|
| Neutral | 01 |
| Calm | 02 |
| Happy | 03 |
| Sad | 04 |
| Angry | 05 |
| Fearful | 06 |
| Disgust | 07 |
| Surprised | 08 |




# 🎯 Sample Results

| Model | Accuracy |
|---|---|
| MLP Baseline | ~75% |
| CNN + BiLSTM | ~85–90% |

---

# 🖼️ Visualizations

The application provides:

- Emotion probability graph
- visualization
- Mel spectrogram analysis

---

# 💡 Future Improvements

- Real-time streaming emotion detection
- Transformer-based architecture
- Multilingual emotion recognition
- Mobile deployment
- Speech-to-text integration
- Emotion-aware chatbot integration

---

-source and available for educational purposes.
