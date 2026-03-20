"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         Heart Rate Monitoring — TensorFlow Deep Learning Pipeline           ║
║                                                                              ║
║  Models:                                                                     ║
║    1. LSTM — Heart Rate Prediction (next N steps)                           ║
║    2. Autoencoder CNN — Anomaly Detection (arrhythmia, artifacts)           ║
║                                                                              ║
║  Input: heart_rate_data.csv  (10 Hz, 6000 samples)                         ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, regularizers
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error,
    classification_report, confusion_matrix, roc_auc_score
)
import seaborn as sns

print(f"TensorFlow version : {tf.__version__}")
print(f"GPU available      : {bool(tf.config.list_physical_devices('GPU'))}")

# ─── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ─── Configuration ─────────────────────────────────────────────────────────────
DATA_PATH       = "heart_rate_data.csv"       # adjust path if needed
OUTPUT_DIR      = "model_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# LSTM prediction config
SEQ_LEN         = 50          # lookback: 5 seconds @ 10 Hz
PRED_HORIZON    = 10          # predict next 1 second (10 steps)
LSTM_BATCH      = 64
LSTM_EPOCHS     = 40

# Autoencoder anomaly detection config
AE_SEQ_LEN      = 100         # 10-second windows
AE_BATCH        = 32
AE_EPOCHS       = 30
ANOMALY_THRESH_PERCENTILE = 95   # threshold for flagging anomaly

# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 1: Loading & Feature Engineering")
print("="*60)

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df):,} samples | columns: {list(df.columns)}")
print(df.describe().round(2))

# ── Feature set for model input ──────────────────────────────────────────────
# Compute additional features
df['hr_norm']       = df['heart_rate_bpm']          # will be scaled below
df['rr_norm']       = df['rr_interval_ms']
df['rr_diff_norm']  = df['rr_diff_ms']

# Rolling features (computed in Python to match Excel)
df['roll_avg_5s']   = df['heart_rate_bpm'].rolling(50,  min_periods=1).mean()
df['roll_avg_30s']  = df['heart_rate_bpm'].rolling(300, min_periods=1).mean()
df['hr_deviation']  = (df['heart_rate_bpm'] - df['roll_avg_5s']).abs()
df['sdnn_10s']      = df['rr_interval_ms'].rolling(100, min_periods=2).std().fillna(0)
df['rmssd_10s']     = df['rr_diff_ms'].rolling(100,     min_periods=2).std().fillna(0)
df['stress_index']  = df['heart_rate_bpm'] / (df['rr_interval_ms'] / 1000) * 100

# Binary anomaly target
df['is_anomaly']    = (df['anomaly_label'] != 'normal').astype(int)

# ── Encode activity phase ─────────────────────────────────────────────────────
phase_enc = LabelEncoder()
df['phase_enc'] = phase_enc.fit_transform(df['activity_phase'])

FEATURES = [
    'heart_rate_bpm', 'rr_interval_ms', 'rr_diff_ms',
    'roll_avg_5s', 'roll_avg_30s', 'hr_deviation',
    'sdnn_10s', 'rmssd_10s', 'stress_index', 'phase_enc'
]
TARGET_HR = 'heart_rate_bpm'

print(f"\nFeature columns: {FEATURES}")
print(f"Anomaly rate   : {df['is_anomaly'].mean()*100:.2f}%")

# ─── Scale features ───────────────────────────────────────────────────────────
scaler_x  = MinMaxScaler()
scaler_hr = MinMaxScaler()

X_scaled  = scaler_x.fit_transform(df[FEATURES].values)
hr_scaled = scaler_hr.fit_transform(df[[TARGET_HR]].values).flatten()

print(f"\nScaled features: X shape = {X_scaled.shape}")

# ══════════════════════════════════════════════════════════════════════════════
# 2. SEQUENCE BUILDER UTILITIES
# ══════════════════════════════════════════════════════════════════════════════
def build_lstm_sequences(X, y, seq_len, pred_horizon):
    """Sliding window sequences for multi-step prediction."""
    Xs, ys = [], []
    for i in range(len(X) - seq_len - pred_horizon):
        Xs.append(X[i : i + seq_len])
        ys.append(y[i + seq_len : i + seq_len + pred_horizon])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)

def build_ae_sequences(X, seq_len, step=10):
    """Non-overlapping (strided) windows for the autoencoder."""
    seqs = []
    for i in range(0, len(X) - seq_len, step):
        seqs.append(X[i : i + seq_len])
    return np.array(seqs, dtype=np.float32)

# ══════════════════════════════════════════════════════════════════════════════
# 3. MODEL 1 — LSTM HEART RATE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  MODEL 1: LSTM — Multi-Step Heart Rate Prediction")
print("="*60)

X_seq, y_seq = build_lstm_sequences(X_scaled, hr_scaled, SEQ_LEN, PRED_HORIZON)
print(f"Sequences: X={X_seq.shape}, y={y_seq.shape}")

# Train / val / test split (60 / 20 / 20)
n      = len(X_seq)
n_tr   = int(n * 0.60)
n_val  = int(n * 0.20)

X_tr, y_tr   = X_seq[:n_tr],        y_seq[:n_tr]
X_val, y_val = X_seq[n_tr:n_tr+n_val], y_seq[n_tr:n_tr+n_val]
X_te, y_te   = X_seq[n_tr+n_val:],  y_seq[n_tr+n_val:]
print(f"Train: {len(X_tr):,}  |  Val: {len(X_val):,}  |  Test: {len(X_te):,}")

# ── Build LSTM model ──────────────────────────────────────────────────────────
def build_lstm_model(seq_len, n_features, pred_horizon):
    inp = keras.Input(shape=(seq_len, n_features), name="input")

    x = layers.LSTM(128, return_sequences=True,
                    kernel_regularizer=regularizers.l2(1e-4),
                    name="lstm_1")(inp)
    x = layers.Dropout(0.2)(x)

    x = layers.LSTM(64, return_sequences=True,
                    kernel_regularizer=regularizers.l2(1e-4),
                    name="lstm_2")(x)
    x = layers.Dropout(0.2)(x)

    x = layers.LSTM(32, return_sequences=False,
                    name="lstm_3")(x)
    x = layers.Dropout(0.1)(x)

    x = layers.Dense(64, activation='relu', name="dense_1")(x)
    x = layers.Dense(32, activation='relu', name="dense_2")(x)
    out = layers.Dense(pred_horizon, name="output")(x)

    model = keras.Model(inp, out, name="HR_LSTM_Predictor")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='huber',           # robust to outliers
        metrics=['mae']
    )
    return model

lstm_model = build_lstm_model(SEQ_LEN, len(FEATURES), PRED_HORIZON)
lstm_model.summary()

lstm_callbacks = [
    callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
    callbacks.ModelCheckpoint(
        filepath=os.path.join(OUTPUT_DIR, "lstm_best.keras"),
        monitor='val_loss', save_best_only=True
    )
]

print("\nTraining LSTM...")
lstm_history = lstm_model.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=LSTM_EPOCHS,
    batch_size=LSTM_BATCH,
    callbacks=lstm_callbacks,
    verbose=1
)

# ── LSTM Evaluation ───────────────────────────────────────────────────────────
y_pred_scaled = lstm_model.predict(X_te, verbose=0)

# Inverse-transform only the first step of predictions for metrics
y_te_1step   = scaler_hr.inverse_transform(y_te[:, :1])
y_pred_1step = scaler_hr.inverse_transform(y_pred_scaled[:, :1])

rmse = np.sqrt(mean_squared_error(y_te_1step, y_pred_1step))
mae  = mean_absolute_error(y_te_1step, y_pred_1step)
ss_res = np.sum((y_te_1step - y_pred_1step)**2)
ss_tot = np.sum((y_te_1step - y_te_1step.mean())**2)
r2   = 1 - ss_res / ss_tot

print(f"\n── LSTM Test Metrics (1-step ahead) ──")
print(f"   RMSE : {rmse:.4f} BPM")
print(f"   MAE  : {mae:.4f} BPM")
print(f"   R²   : {r2:.4f}")

# ── Plot LSTM results ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("LSTM Heart Rate Prediction", fontsize=14, fontweight='bold')

# Training curves
ax = axes[0]
ax.plot(lstm_history.history['loss'],     label='Train Loss', color='royalblue')
ax.plot(lstm_history.history['val_loss'], label='Val Loss',   color='tomato')
ax.set_title("Training & Validation Loss (Huber)")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
ax.legend(); ax.grid(alpha=0.3)

# Prediction vs Actual (first 300 test samples)
ax = axes[1]
n_plot = min(300, len(y_te_1step))
ax.plot(y_te_1step[:n_plot],   label='Actual HR',    color='royalblue', linewidth=1)
ax.plot(y_pred_1step[:n_plot], label='Predicted HR', color='tomato',    linewidth=1, linestyle='--')
ax.set_title(f"HR Prediction vs Actual\nRMSE={rmse:.2f} BPM  R²={r2:.4f}")
ax.set_xlabel("Sample"); ax.set_ylabel("Heart Rate (BPM)")
ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "lstm_results.png"), dpi=150, bbox_inches='tight')
plt.close()
print(f"Plot saved: {OUTPUT_DIR}/lstm_results.png")

# ══════════════════════════════════════════════════════════════════════════════
# 4. MODEL 2 — CNN AUTOENCODER FOR ANOMALY DETECTION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  MODEL 2: CNN Autoencoder — Anomaly Detection")
print("="*60)

# Use only HR + RR features for autoencoder (3 channels)
AE_FEATURES = ['heart_rate_bpm', 'rr_interval_ms', 'rr_diff_ms']
scaler_ae   = MinMaxScaler()
ae_data     = scaler_ae.fit_transform(df[AE_FEATURES].values).astype(np.float32)

# Build windowed sequences
ae_seqs         = build_ae_sequences(ae_data, AE_SEQ_LEN, step=5)
ae_labels_win   = []
for i in range(0, len(ae_data) - AE_SEQ_LEN, 5):
    seg_labels = df['is_anomaly'].values[i : i + AE_SEQ_LEN]
    ae_labels_win.append(1 if seg_labels.sum() > 0 else 0)
ae_labels_win = np.array(ae_labels_win)

print(f"AE windows: {ae_seqs.shape} | anomaly windows: {ae_labels_win.sum()}")

# Train autoencoder ONLY on normal windows (unsupervised)
normal_mask = ae_labels_win == 0
ae_normal   = ae_seqs[normal_mask]

ae_tr, ae_val = train_test_split(ae_normal, test_size=0.15, random_state=SEED)
print(f"AE Train (normal only): {len(ae_tr):,}  |  Val: {len(ae_val):,}")

# ── Build CNN Autoencoder ─────────────────────────────────────────────────────
def build_cnn_autoencoder(seq_len, n_channels):
    inp = keras.Input(shape=(seq_len, n_channels), name="ae_input")

    # ── Encoder ──
    x = layers.Conv1D(32, 7, padding='same', activation='relu')(inp)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(16, 5, padding='same', activation='relu')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(8,  3, padding='same', activation='relu')(x)
    encoded = layers.MaxPooling1D(2, name="latent")(x)   # bottleneck

    # ── Decoder ──
    x = layers.Conv1D(8,  3, padding='same', activation='relu')(encoded)
    x = layers.UpSampling1D(2)(x)
    x = layers.Conv1D(16, 5, padding='same', activation='relu')(x)
    x = layers.UpSampling1D(2)(x)
    x = layers.Conv1D(32, 7, padding='same', activation='relu')(x)
    x = layers.UpSampling1D(2)(x)

    # Trim/pad back to original seq_len
    x = layers.Lambda(lambda t: t[:, :seq_len, :])(x)
    decoded = layers.Conv1D(n_channels, 3, padding='same', activation='sigmoid',
                            name="ae_output")(x)

    ae = keras.Model(inp, decoded, name="HR_CNN_Autoencoder")
    ae.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse')
    return ae

ae_model = build_cnn_autoencoder(AE_SEQ_LEN, len(AE_FEATURES))
ae_model.summary()

ae_callbacks = [
    callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
    callbacks.ModelCheckpoint(
        filepath=os.path.join(OUTPUT_DIR, "ae_best.keras"),
        monitor='val_loss', save_best_only=True
    )
]

print("\nTraining CNN Autoencoder (normal windows only)...")
ae_history = ae_model.fit(
    ae_tr, ae_tr,
    validation_data=(ae_val, ae_val),
    epochs=AE_EPOCHS,
    batch_size=AE_BATCH,
    callbacks=ae_callbacks,
    verbose=1
)

# ── Compute reconstruction errors on ALL windows ──────────────────────────────
ae_reconstructed  = ae_model.predict(ae_seqs, verbose=0)
recon_errors      = np.mean(np.square(ae_seqs - ae_reconstructed), axis=(1, 2))

# Threshold set at 95th percentile of normal-window errors
normal_errors = recon_errors[normal_mask]
threshold     = np.percentile(normal_errors, ANOMALY_THRESH_PERCENTILE)
print(f"\nAnomaly threshold (P{ANOMALY_THRESH_PERCENTILE} of normal): {threshold:.6f}")

ae_preds = (recon_errors > threshold).astype(int)

# ── Evaluation ────────────────────────────────────────────────────────────────
print("\n── Autoencoder Anomaly Detection Report ──")
print(classification_report(ae_labels_win, ae_preds,
                             target_names=['Normal', 'Anomaly']))

try:
    auc = roc_auc_score(ae_labels_win, recon_errors)
    print(f"ROC-AUC Score: {auc:.4f}")
except Exception:
    print("ROC-AUC: could not compute (check class distribution)")

# ── Plot Autoencoder results ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("CNN Autoencoder — Anomaly Detection", fontsize=14, fontweight='bold')

# Loss curves
ax = axes[0]
ax.plot(ae_history.history['loss'],     label='Train', color='royalblue')
ax.plot(ae_history.history['val_loss'], label='Val',   color='tomato')
ax.set_title("Autoencoder Training Loss")
ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
ax.legend(); ax.grid(alpha=0.3)

# Reconstruction error distribution
ax = axes[1]
ax.hist(recon_errors[normal_mask],       bins=60, alpha=0.7, color='royalblue', label='Normal')
ax.hist(recon_errors[~normal_mask],      bins=20, alpha=0.7, color='tomato',    label='Anomaly')
ax.axvline(threshold, color='black', linestyle='--', linewidth=2, label=f'Threshold={threshold:.5f}')
ax.set_title("Reconstruction Error Distribution")
ax.set_xlabel("MSE"); ax.set_ylabel("Count")
ax.legend(); ax.grid(alpha=0.3)

# Reconstruction error over time
ax = axes[2]
time_win = np.arange(len(recon_errors)) * 5 * SAMPLING_RATE   # step=5, 0.1s/sample
ax.plot(time_win, recon_errors, color='royalblue', linewidth=0.7, label='Recon Error')
ax.axhline(threshold, color='red', linestyle='--', linewidth=1.5, label='Threshold')
anomaly_win_times = time_win[ae_labels_win == 1]
ax.scatter(anomaly_win_times,
           recon_errors[ae_labels_win == 1],
           color='tomato', s=15, zorder=5, label='True Anomaly')
ax.set_title("Reconstruction Error Over Time")
ax.set_xlabel("Time (s)"); ax.set_ylabel("MSE")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "ae_results.png"), dpi=150, bbox_inches='tight')
plt.close()
print(f"Plot saved: {OUTPUT_DIR}/ae_results.png")

# ── Confusion Matrix ──────────────────────────────────────────────────────────
cm = confusion_matrix(ae_labels_win, ae_preds)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Anomaly'],
            yticklabels=['Normal', 'Anomaly'], ax=ax)
ax.set_title("Anomaly Detection — Confusion Matrix")
ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150, bbox_inches='tight')
plt.close()
print(f"Plot saved: {OUTPUT_DIR}/confusion_matrix.png")

# ══════════════════════════════════════════════════════════════════════════════
# 5. SAVE MODELS & FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
lstm_model.save(os.path.join(OUTPUT_DIR, "lstm_hr_predictor.keras"))
ae_model.save(os.path.join(OUTPUT_DIR,   "cnn_ae_anomaly_detector.keras"))

print("\n" + "="*60)
print("  FINAL SUMMARY")
print("="*60)
print(f"  LSTM Prediction  → RMSE: {rmse:.2f} BPM  |  MAE: {mae:.2f} BPM  |  R²: {r2:.4f}")
try:
    print(f"  AE Anomaly Det.  → ROC-AUC: {auc:.4f}  |  Threshold: {threshold:.6f}")
except:
    pass
print(f"\n  Saved files in ./{OUTPUT_DIR}/:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"    - {f}")
print("="*60)

# ══════════════════════════════════════════════════════════════════════════════
# 6. INFERENCE HELPER — Load & Predict on New Data
# ══════════════════════════════════════════════════════════════════════════════
def predict_heart_rate(new_sequence: np.ndarray) -> np.ndarray:
    """
    Predict next PRED_HORIZON heart rate values from a new sequence.

    Args:
        new_sequence: np.ndarray of shape (SEQ_LEN, len(FEATURES))
                      — raw (unscaled) feature values

    Returns:
        np.ndarray of shape (PRED_HORIZON,) — predicted BPM values
    """
    seq_scaled = scaler_x.transform(new_sequence)
    seq_in     = seq_scaled[np.newaxis, ...]       # (1, SEQ_LEN, n_features)
    pred_scaled = lstm_model.predict(seq_in, verbose=0)
    return scaler_hr.inverse_transform(pred_scaled).flatten()


def detect_anomaly(new_window: np.ndarray) -> dict:
    """
    Detect whether a new window is anomalous.

    Args:
        new_window: np.ndarray of shape (AE_SEQ_LEN, len(AE_FEATURES))
                    — raw (unscaled) [heart_rate_bpm, rr_interval_ms, rr_diff_ms]

    Returns:
        dict with 'is_anomaly' (bool), 'reconstruction_error' (float),
        'threshold' (float), 'confidence' (float)
    """
    win_scaled  = scaler_ae.transform(new_window)[np.newaxis, ...]
    recon       = ae_model.predict(win_scaled, verbose=0)
    error       = float(np.mean(np.square(win_scaled - recon)))
    return {
        'is_anomaly':          error > threshold,
        'reconstruction_error': error,
        'threshold':           threshold,
        'confidence':          min(error / threshold, 5.0)   # >1 = anomalous
    }


if __name__ == "__main__":
    print("\n── Quick inference demo ──")
    # Grab a normal window from data
    sample_seq = df[FEATURES].values[100 : 100 + SEQ_LEN]
    pred_bpm   = predict_heart_rate(sample_seq)
    print(f"Predicted HR (next {PRED_HORIZON} steps): {np.round(pred_bpm, 2)}")

    sample_win = df[AE_FEATURES].values[100 : 100 + AE_SEQ_LEN]
    result     = detect_anomaly(sample_win)
    print(f"Anomaly detection on normal window: {result}")

    # Grab a tachycardia window
    tachy_win  = df[AE_FEATURES].values[2490 : 2490 + AE_SEQ_LEN]
    result_t   = detect_anomaly(tachy_win)
    print(f"Anomaly detection on tachycardia window: {result_t}")
