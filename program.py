import os
from pathlib import Path

if os.name != "nt" and not os.environ.get("DISPLAY"):
  os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.text import Tokenizer

# 1. Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# 2. Paths & dataset configuration
FOLDER_PATH = Path(r"C:\Users\nirve\Desktop\spam_classifier")
TRAIN_FILE = FOLDER_PATH / "training.csv"
VAL_FILE = FOLDER_PATH / "validation.csv"
TEST_FILE = FOLDER_PATH / "Test.csv"

TEXT_COLUMN = "v2"  # Change to 'text' or 'message' if your columns differ
LABEL_COLUMN = "v1"  # Change to 'label' or 'category' if your columns differ

IMG_SIZE = 96
MAX_WORDS = 10000
BATCH_SIZE = 32
EPOCHS = 10


def normalize_labels(series: pd.Series) -> np.ndarray:
  label_map = {
      "spam": 1,
      "1": 1,
      "1.0": 1,
      "true": 1,
      "yes": 1,
      "ham": 0,
      "0": 0,
      "0.0": 0,
      "false": 0,
      "no": 0,
      "not spam": 0,
      "not_spam": 0,
  }

  if pd.api.types.is_bool_dtype(series):
    cleaned = series.astype(int)
  elif pd.api.types.is_numeric_dtype(series):
    cleaned = pd.to_numeric(series, errors="coerce")
  else:
    as_str = series.astype(str).str.strip().str.lower()
    cleaned = as_str.map(label_map)
    still_na = cleaned.isna()
    if still_na.any():
      cleaned.loc[still_na] = pd.to_numeric(
          as_str[still_na], errors="coerce"
      )

  if cleaned.isna().any():
    bad_vals = series[cleaned.isna()].unique()[:10]
    raise ValueError(f"Unrecognized label values found: {bad_vals}")

  arr = cleaned.astype(np.int32).values
  if not set(np.unique(arr)).issubset({0, 1}):
    raise ValueError(f"Labels must be binary 0/1, found: {np.unique(arr)}")
  return arr


def load_split_file(
    file_path: Path, text_col: str, label_col: str, split_name: str
) -> tuple[np.ndarray, np.ndarray]:
  if not file_path.is_file():
    raise FileNotFoundError(f"Missing {split_name} file: {file_path}")

  try:
    df = pd.read_csv(file_path, encoding="utf-8")
  except UnicodeDecodeError:
    df = pd.read_csv(file_path, encoding="latin1")

  if text_col not in df.columns or label_col not in df.columns:
    raise ValueError(
        f"Expected '{text_col}' and '{label_col}' in {file_path.name}, "
        f"found: {list(df.columns)}"
    )

  df = df[[text_col, label_col]].dropna(subset=[text_col, label_col]).copy()
  df[text_col] = df[text_col].astype(str).str.strip()
  df = df[df[text_col].str.len() > 0]

  labels = normalize_labels(df[label_col])
  texts = df[text_col].to_numpy(dtype=object)

  print(
      f"[{split_name}] {file_path.name}: {len(texts)} rows "
      f"(Ham=0: {int(np.sum(labels == 0))}, Spam=1: {int(np.sum(labels == 1))})"
  )
  return texts, labels


def emails_to_pseudo_images(
    text_list: np.ndarray,
    tok: Tokenizer,
    img_size: int = 96,
    max_words: int = 10000,
) -> np.ndarray:
  vocab_cap = tok.num_words if tok.num_words else max_words
  total_pixels = img_size * img_size
  sequences = tok.texts_to_sequences(text_list)
  images = np.zeros((len(sequences), img_size, img_size, 3), dtype=np.float32)

  for idx, seq in enumerate(sequences):
    arr = np.asarray(seq[:total_pixels], dtype=np.float32)
    if arr.size < total_pixels:
      arr = np.pad(arr, (0, total_pixels - arr.size), mode="constant")

    channel = np.clip((arr / float(vocab_cap)) * 255.0, 0.0, 255.0)
    grid = channel.reshape(img_size, img_size)
    images[idx] = np.stack([grid, grid, grid], axis=-1)

  return preprocess_input(images)


def build_mobilenetv2_classifier(img_size: int = 96) -> tf.keras.Model:
  base_model = MobileNetV2(
      input_shape=(img_size, img_size, 3),
      include_top=False,
      weights="imagenet",
  )
  base_model.trainable = False

  inputs = layers.Input(shape=(img_size, img_size, 3))
  x = base_model(inputs, training=False)
  x = layers.GlobalAveragePooling2D()(x)
  x = layers.Dropout(0.3)(x)
  outputs = layers.Dense(1, activation="sigmoid")(x)

  model = models.Model(inputs, outputs, name="spam_mobilenetv2")
  model.compile(
      optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
      loss="binary_crossentropy",
      metrics=["accuracy"],
  )
  return model


def plot_results(
    history: tf.keras.callbacks.History,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
) -> None:
  fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
  epochs_range = range(1, len(history.history["loss"]) + 1)

  # 1. Training vs. Validation Accuracy
  axes[0].plot(
      epochs_range,
      history.history["accuracy"],
      marker="o",
      label="Train Accuracy",
  )
  axes[0].plot(
      epochs_range,
      history.history["val_accuracy"],
      marker="s",
      label="Validation Accuracy",
  )
  axes[0].set_title("Training vs. Validation Accuracy")
  axes[0].set_xlabel("Epoch")
  axes[0].set_ylabel("Accuracy")
  axes[0].set_xticks(list(epochs_range))
  axes[0].legend()
  axes[0].grid(True)

  # 2. Training vs. Validation Loss
  axes[1].plot(
      epochs_range, history.history["loss"], marker="o", label="Train Loss"
  )
  axes[1].plot(
      epochs_range,
      history.history["val_loss"],
      marker="s",
      label="Validation Loss",
  )
  axes[1].set_title("Training vs. Validation Loss")
  axes[1].set_xlabel("Epoch")
  axes[1].set_ylabel("Binary Cross-Entropy Loss")
  axes[1].set_xticks(list(epochs_range))
  axes[1].legend()
  axes[1].grid(True)

  # 3. Confusion Matrix
  cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
  disp = ConfusionMatrixDisplay(
      confusion_matrix=cm, display_labels=["Ham (0)", "Spam (1)"]
  )
  disp.plot(ax=axes[2], cmap="Blues", colorbar=False)
  axes[2].set_title("Confusion Matrix (Test Set)")

  plt.tight_layout()
  plt.savefig(output_path, dpi=300, bbox_inches="tight")
  print(f"\nSaved plots to: {output_path}")

  if plt.get_backend().lower() != "agg":
    plt.show()
  plt.close(fig)


def main() -> None:
  X_train_text, y_train = load_split_file(
      TRAIN_FILE, TEXT_COLUMN, LABEL_COLUMN, "Train"
  )
  X_val_text, y_val = load_split_file(
      VAL_FILE, TEXT_COLUMN, LABEL_COLUMN, "Validation"
  )
  X_test_text, y_test = load_split_file(
      TEST_FILE, TEXT_COLUMN, LABEL_COLUMN, "Test"
  )

  # Fit tokenizer strictly on training data
  tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
  tokenizer.fit_on_texts(X_train_text)

  X_train = emails_to_pseudo_images(
      X_train_text, tokenizer, img_size=IMG_SIZE, max_words=MAX_WORDS
  )
  X_val = emails_to_pseudo_images(
      X_val_text, tokenizer, img_size=IMG_SIZE, max_words=MAX_WORDS
  )
  X_test = emails_to_pseudo_images(
      X_test_text, tokenizer, img_size=IMG_SIZE, max_words=MAX_WORDS
  )

  train_ds = (
      tf.data.Dataset.from_tensor_slices((X_train, y_train.astype(np.float32)))
      .shuffle(buffer_size=len(X_train), seed=SEED, reshuffle_each_iteration=True)
      .batch(BATCH_SIZE)
      .prefetch(tf.data.AUTOTUNE)
  )
  val_ds = (
      tf.data.Dataset.from_tensor_slices((X_val, y_val.astype(np.float32)))
      .batch(BATCH_SIZE)
      .prefetch(tf.data.AUTOTUNE)
  )
  test_ds = (
      tf.data.Dataset.from_tensor_slices(X_test)
      .batch(BATCH_SIZE)
      .prefetch(tf.data.AUTOTUNE)
  )

  model = build_mobilenetv2_classifier(img_size=IMG_SIZE)

  history = model.fit(
      train_ds,
      validation_data=val_ds,
      epochs=EPOCHS,
      verbose=1,
  )

  y_pred_probs = model.predict(test_ds, verbose=0).ravel()
  y_pred = (y_pred_probs >= 0.5).astype(int)
  y_true = y_test.astype(int)

  acc = accuracy_score(y_true, y_pred)
  prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
  rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
  f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
  cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

  print("\n=== Test Set Evaluation Metrics (Positive Class = Spam [1]) ===")
  print(f"Accuracy : {acc:.4f}")
  print(f"Precision: {prec:.4f}")
  print(f"Recall   : {rec:.4f}")
  print(f"F1-Score : {f1:.4f}")

  print("\n=== Confusion Matrix [rows=Actual, cols=Predicted] ===")
  print(cm)

  print("\n=== Classification Report ===")
  print(
      classification_report(
          y_true,
          y_pred,
          labels=[0, 1],
          target_names=["Ham (0)", "Spam (1)"],
          zero_division=0,
      )
  )

  plot_results(
      history=history,
      y_true=y_true,
      y_pred=y_pred,
      output_path=FOLDER_PATH / "evaluation_results.png",
  )


if __name__ == "__main__":
  main()