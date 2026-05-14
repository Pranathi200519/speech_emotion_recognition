# ============================================================
# STEP 4: Gradio Live Demo — Record mic or upload audio
# Run: python step4_gradio_demo.py
# Opens in browser at: http://localhost:7860
# ============================================================

import os
import pickle
import numpy as np
import librosa
import gradio as gr
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import warnings
warnings.filterwarnings("ignore")

# ── Config ───────────────────────────────────────────────────
MODEL_PATH  = "models/CNN_BiLSTM.h5"
SCALER_PATH = "models/scaler.pkl"

EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]

EMOTION_EMOJIS = {
    "neutral":   "😐",
    "calm":      "😌",
    "happy":     "😄",
    "sad":       "😢",
    "angry":     "😡",
    "fearful":   "😨",
    "disgust":   "🤢",
    "surprised": "😲",
}

EMOTION_COLORS = {
    "neutral":   "#9E9E9E",
    "calm":      "#4FC3F7",
    "happy":     "#FFD54F",
    "sad":       "#5C6BC0",
    "angry":     "#EF5350",
    "fearful":   "#AB47BC",
    "disgust":   "#66BB6A",
    "surprised": "#FF7043",
}


# ── Load model & scaler ──────────────────────────────────────
def load_model_and_scaler():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}.\n"
            "Please run step3_train_model.py first."
        )
    model = tf.keras.models.load_model(MODEL_PATH)

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    print("✅ Model and scaler loaded.")
    return model, scaler


# ── Feature extraction (same as training) ────────────────────
def extract_features_from_array(audio, sr, n_mfcc=40):
    target_length = sr * 3
    if len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)))
    else:
        audio = audio[:target_length]

    mfcc       = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean  = np.mean(mfcc.T, axis=0)
    mfcc_std   = np.std(mfcc.T, axis=0)
    chroma     = librosa.feature.chroma_stft(y=audio, sr=sr)
    chroma_mean = np.mean(chroma.T, axis=0)
    mel        = librosa.feature.melspectrogram(y=audio, sr=sr)
    mel_mean   = np.mean(mel.T, axis=0)

    return np.concatenate([mfcc_mean, mfcc_std, chroma_mean, mel_mean])


# ── Waveform + spectrogram plot ───────────────────────────────
def plot_audio_analysis(audio, sr):
    fig, axes = plt.subplots(2, 1, figsize=(8, 4), facecolor="#0f0f0f")
    fig.subplots_adjust(hspace=0.4)

    # Waveform
    axes[0].set_facecolor("#0f0f0f")
    time = np.linspace(0, len(audio) / sr, len(audio))
    axes[0].plot(time, audio, color="#4FC3F7", linewidth=0.6, alpha=0.9)
    axes[0].set_title("Waveform", color="white", fontsize=10)
    axes[0].set_xlabel("Time (s)", color="#9E9E9E", fontsize=8)
    axes[0].tick_params(colors="#9E9E9E", labelsize=7)
    for spine in axes[0].spines.values():
        spine.set_edgecolor("#333")

    # Mel spectrogram
    axes[1].set_facecolor("#0f0f0f")
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr)
    mel_db   = librosa.power_to_db(mel_spec, ref=np.max)
    img = librosa.display.specshow(
        mel_db, sr=sr, x_axis="time", y_axis="mel",
        ax=axes[1], cmap="magma"
    )
    axes[1].set_title("Mel Spectrogram", color="white", fontsize=10)
    axes[1].set_xlabel("Time (s)", color="#9E9E9E", fontsize=8)
    axes[1].set_ylabel("Hz", color="#9E9E9E", fontsize=8)
    axes[1].tick_params(colors="#9E9E9E", labelsize=7)
    for spine in axes[1].spines.values():
        spine.set_edgecolor("#333")

    plt.tight_layout()
    return fig


# ── Probability bar chart ─────────────────────────────────────
def plot_probabilities(probs):
    fig, ax = plt.subplots(figsize=(7, 3.5), facecolor="#0f0f0f")
    ax.set_facecolor("#0f0f0f")

    colors = [EMOTION_COLORS[e] for e in EMOTIONS]
    bars = ax.barh(EMOTIONS, probs * 100, color=colors, height=0.55, alpha=0.85)

    # Highlight the top prediction
    top_idx = np.argmax(probs)
    bars[top_idx].set_alpha(1.0)
    bars[top_idx].set_edgecolor("white")
    bars[top_idx].set_linewidth(1.5)

    for bar, prob in zip(bars, probs):
        ax.text(
            bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{prob*100:.1f}%", va="center", ha="left",
            color="white", fontsize=8
        )

    ax.set_xlim(0, 115)
    ax.set_xlabel("Confidence (%)", color="#9E9E9E", fontsize=9)
    ax.set_title("Emotion Probabilities", color="white", fontsize=11, pad=10)
    ax.tick_params(colors="white", labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")

    plt.tight_layout()
    return fig


# ── Main prediction function ──────────────────────────────────
model, scaler = None, None


def predict_emotion(audio_input):
    global model, scaler
    if model is None:
        model, scaler = load_model_and_scaler()

    if audio_input is None:
        return "No audio provided.", None, None

    # Gradio passes (sample_rate, audio_array) for mic/upload
    sr, audio = audio_input
    audio = audio.astype(np.float32)

    # Stereo → Mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Normalize
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))

    # Extract features
    features = extract_features_from_array(audio, sr)
    features = scaler.transform(features.reshape(1, -1))

    # Predict
    probs    = model.predict(features, verbose=0)[0]
    top_idx  = np.argmax(probs)
    emotion  = EMOTIONS[top_idx]
    confidence = probs[top_idx] * 100

    # Result label
    emoji  = EMOTION_EMOJIS[emotion]
    result = f"{emoji}  {emotion.upper()}   ({confidence:.1f}% confidence)"

    # Plots
    analysis_fig = plot_audio_analysis(audio, sr)
    probs_fig    = plot_probabilities(probs)

    return result, analysis_fig, probs_fig


# ── Gradio UI ────────────────────────────────────────────────
css = """
body { background: #0a0a0a; }
.gradio-container { max-width: 900px; margin: 0 auto; }
#result-box { font-size: 28px; font-weight: bold; text-align: center;
              padding: 20px; border-radius: 12px;
              background: #1a1a2e; color: white; }
"""

with gr.Blocks(css=css, title="Speech Emotion Recognition") as demo:
    gr.Markdown("""
    # 🎙️ Speech Emotion Recognition
    ### AIML Placement Project — CNN + BiLSTM on RAVDESS Dataset
    Record your voice or upload a `.wav` file to detect emotion in real time.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="numpy",
                label="Record or upload audio",
            )
            predict_btn = gr.Button("Detect Emotion", variant="primary", size="lg")

            gr.Markdown("""
            **Tips for best results:**
            - Speak for 2–3 seconds
            - Express the emotion clearly
            - Use a quiet environment
            - Supported: `.wav`, `.mp3`, `.ogg`
            """)

        with gr.Column(scale=2):
            result_label = gr.Textbox(
                label="Detected Emotion",
                elem_id="result-box",
                interactive=False,
            )
            prob_plot = gr.Plot(label="Emotion Probabilities")

    analysis_plot = gr.Plot(label="Audio Analysis (Waveform + Mel Spectrogram)")

    predict_btn.click(
        fn=predict_emotion,
        inputs=[audio_input],
        outputs=[result_label, analysis_plot, prob_plot],
    )

    # Auto-predict on audio change
    audio_input.change(
        fn=predict_emotion,
        inputs=[audio_input],
        outputs=[result_label, analysis_plot, prob_plot],
    )

    gr.Markdown("""
    ---
    **Model:** CNN + BiLSTM  |  **Dataset:** RAVDESS (1,440 clips × 5 augmentations)
    |  **Features:** 40 MFCC + 40 MFCC-std + 12 Chroma + 128 Mel = 220-dim vector
    |  **Emotions:** neutral, calm, happy, sad, angry, fearful, disgust, surprised
    """)


if __name__ == "__main__":
    print("Starting Gradio demo...")
    print("Open browser at: http://localhost:7860\n")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
