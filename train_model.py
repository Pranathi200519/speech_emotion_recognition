# ============================================================
# STEP 3: Train CNN + BiLSTM Model
# Run: python step3_train_model.py
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Dense, Dropout, BatchNormalization,
    Conv1D, MaxPooling1D, Flatten,
    LSTM, Bidirectional, Input, Reshape
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.utils import to_categorical
import warnings
warnings.filterwarnings("ignore")

# ── Config ──────────────────────────────────────────────────
FEATURES_DIR = "data/features"
MODELS_DIR   = "models"
PLOTS_DIR    = "plots"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

EMOTIONS     = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
NUM_CLASSES  = len(EMOTIONS)
EPOCHS       = 100
BATCH_SIZE   = 32
RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


# ── Load data ────────────────────────────────────────────────
def load_data():
    X = np.load(f"{FEATURES_DIR}/X_features.npy")
    y = np.load(f"{FEATURES_DIR}/y_labels.npy")
    print(f"Loaded X: {X.shape}, y: {y.shape}")

    # Normalize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Save scaler for inference
    import pickle
    with open(f"{MODELS_DIR}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # Train / validation / test split (70 / 15 / 15)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp
    )

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # One-hot encode labels
    y_train_cat = to_categorical(y_train, NUM_CLASSES)
    y_val_cat   = to_categorical(y_val,   NUM_CLASSES)
    y_test_cat  = to_categorical(y_test,  NUM_CLASSES)

    return (X_train, X_val, X_test,
            y_train_cat, y_val_cat, y_test_cat,
            y_train, y_val, y_test)


# ── Model 1: MLP Baseline ───────────────────────────────────
def build_mlp(input_shape):
    model = Sequential([
        Dense(512, activation="relu", input_shape=(input_shape,)),
        BatchNormalization(),
        Dropout(0.4),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.4),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(NUM_CLASSES, activation="softmax"),
    ], name="MLP_Baseline")
    return model


# ── Model 2: CNN + BiLSTM (Main model) ──────────────────────
def build_cnn_bilstm(input_shape):
    """
    Architecture:
    Features (220,) → Reshape to (220,1) for Conv1D
    → Conv1D blocks (capture local patterns in features)
    → Bidirectional LSTM (capture long-range temporal patterns)
    → Dense → Softmax
    """
    inputs = Input(shape=(input_shape,))

    # Reshape flat vector to sequence for Conv1D
    x = Reshape((input_shape, 1))(inputs)

    # CNN Block 1
    x = Conv1D(64, kernel_size=5, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.3)(x)

    # CNN Block 2
    x = Conv1D(128, kernel_size=5, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.3)(x)

    # CNN Block 3
    x = Conv1D(256, kernel_size=3, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.3)(x)

    # Bidirectional LSTM (captures patterns in both directions)
    x = Bidirectional(LSTM(128, return_sequences=True))(x)
    x = Dropout(0.3)(x)
    x = Bidirectional(LSTM(64))(x)
    x = Dropout(0.3)(x)

    # Classifier head
    x = Dense(128, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    outputs = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs, outputs, name="CNN_BiLSTM")
    return model


# ── Training ─────────────────────────────────────────────────
def train_model(model, X_train, y_train, X_val, y_val, model_name):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=15, restore_best_weights=True, verbose=1),
        ModelCheckpoint(f"{MODELS_DIR}/{model_name}.h5", monitor="val_accuracy",
                        save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7,
                          min_lr=1e-6, verbose=1),
    ]

    print(f"\n{'='*50}")
    print(f"Training {model_name}...")
    print(f"{'='*50}\n")

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )
    return history


# ── Evaluation & Plots ───────────────────────────────────────
def plot_training_history(history, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name} — Training History", fontsize=14, fontweight="bold")

    # Accuracy
    axes[0].plot(history.history["accuracy"],     label="Train", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val",   linewidth=2)
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"],     label="Train", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val",   linewidth=2)
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/{model_name}_history.png", dpi=150)
    plt.show()
    print(f"Saved: {PLOTS_DIR}/{model_name}_history.png")


def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis] * 100

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_pct, annot=True, fmt=".1f",
        xticklabels=EMOTIONS, yticklabels=EMOTIONS,
        cmap="Blues", linewidths=0.5,
    )
    plt.title(f"{model_name} — Confusion Matrix (%)", fontsize=13, fontweight="bold")
    plt.ylabel("True Emotion")
    plt.xlabel("Predicted Emotion")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/{model_name}_confusion.png", dpi=150)
    plt.show()
    print(f"Saved: {PLOTS_DIR}/{model_name}_confusion.png")


def evaluate_model(model, X_test, y_test_cat, y_test_raw, model_name):
    loss, accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"\n{'='*50}")
    print(f"{model_name} — Test Results")
    print(f"{'='*50}")
    print(f"Test Accuracy : {accuracy*100:.2f}%")
    print(f"Test Loss     : {loss:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

    print(f"\nClassification Report:")
    print(classification_report(y_test_raw, y_pred, target_names=EMOTIONS))

    plot_confusion_matrix(y_test_raw, y_pred, model_name)
    return accuracy


# ── Main ─────────────────────────────────────────────────────
if __name__ == "__main__":
    # Load data
    (X_train, X_val, X_test,
     y_train_cat, y_val_cat, y_test_cat,
     y_train_raw, y_val_raw, y_test_raw) = load_data()

    input_dim = X_train.shape[1]  # 220

    results = {}

    # ── Train MLP Baseline ──
    mlp = build_mlp(input_dim)
    h1  = train_model(mlp, X_train, y_train_cat, X_val, y_val_cat, "MLP_Baseline")
    plot_training_history(h1, "MLP_Baseline")
    results["MLP Baseline"] = evaluate_model(mlp, X_test, y_test_cat, y_test_raw, "MLP_Baseline")

    # ── Train CNN + BiLSTM ──
    cnn_lstm = build_cnn_bilstm(input_dim)
    h2 = train_model(cnn_lstm, X_train, y_train_cat, X_val, y_val_cat, "CNN_BiLSTM")
    plot_training_history(h2, "CNN_BiLSTM")
    results["CNN + BiLSTM"] = evaluate_model(cnn_lstm, X_test, y_test_cat, y_test_raw, "CNN_BiLSTM")

    # ── Model Comparison ──
    print(f"\n{'='*50}")
    print("Model Comparison Summary")
    print(f"{'='*50}")
    for name, acc in results.items():
        bar = "█" * int(acc * 40)
        print(f"  {name:20s}: {acc*100:5.2f}%  {bar}")
    print()
    print("✅ Best model saved to: models/CNN_BiLSTM.h5")
    print("Next → run: python step4_gradio_demo.py")
