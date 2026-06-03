from __future__ import annotations

import argparse
import json
import os
from typing import List, Tuple

import librosa
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms
from transformers import AutoModelForSequenceClassification, AutoTokenizer


TARGET_EMOTIONS = ["happy", "sad", "angry", "neutral", "fear"]
TEXT_MAP = {
    "joy": "happy",
    "happiness": "happy",
    "happy": "happy",
    "surprise": "happy",
    "sad": "sad",
    "sadness": "sad",
    "anger": "angry",
    "angry": "angry",
    "disgust": "angry",
    "neutral": "neutral",
    "fear": "fear",
    "nervousness": "fear",
    "anxious": "fear",
}


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _text_model_exists(output_root: str) -> bool:
    d = os.path.join(output_root, "text_emotion")
    return os.path.isfile(os.path.join(d, "config.json"))


def _audio_model_exists(output_root: str) -> bool:
    d = os.path.join(output_root, "audio_emotion")
    return os.path.isfile(os.path.join(d, "model.pt")) and os.path.isfile(os.path.join(d, "labels.json"))


def _image_model_exists(output_root: str) -> bool:
    d = os.path.join(output_root, "image_emotion")
    return os.path.isfile(os.path.join(d, "model.pt")) and os.path.isfile(os.path.join(d, "labels.json"))


def _norm_label(label: str) -> str:
    return TEXT_MAP.get(str(label).strip().lower(), "neutral")


class AudioEmotionMLP(torch.nn.Module):
    def __init__(self, in_features: int = 26, num_classes: int = 5) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_features, 64),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _mfcc_features(path: str) -> np.ndarray:
    signal, sr = librosa.load(path, sr=16000, mono=True)
    signal = librosa.util.normalize(signal)
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
    return np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)]).astype(np.float32)


class TextDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_len: int = 160) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def train_text(
    text_csv: str,
    output_dir: str,
    epochs: int = 1,
    batch_size: int = 16,
    data_fraction: float = 0.25,
) -> None:
    df = pd.read_csv(text_csv)
    if "text" not in df.columns:
        raise ValueError("Text dataset must contain a 'text' column.")

    label_cols = [c for c in df.columns if c not in {"id", "text", "example_very_unclear"}]
    if not label_cols:
        raise ValueError("No label columns found in text dataset.")

    df = df.copy()
    df["raw_label"] = df[label_cols].idxmax(axis=1)
    df["label"] = df["raw_label"].map(_norm_label)
    df = df[df["text"].notna()]
    df = df[df["label"].isin(TARGET_EMOTIONS)]

    frac = min(max(float(data_fraction), 0.01), 1.0)
    n_use = max(1, int(len(df) * frac))
    df = df.sample(n=n_use, random_state=42).reset_index(drop=True)
    print(f"  Using {len(df)} rows ({frac:.0%} of filtered data).")

    label_to_id = {e: i for i, e in enumerate(TARGET_EMOTIONS)}
    labels = [label_to_id[v] for v in df["label"].tolist()]
    texts = [str(t) for t in df["text"].tolist()]

    split = int(len(texts) * 0.9)
    train_ds = TextDataset(texts[:split], labels[:split], AutoTokenizer.from_pretrained("distilbert-base-uncased"))
    val_ds = TextDataset(texts[split:], labels[split:], AutoTokenizer.from_pretrained("distilbert-base-uncased"))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        "huawei-noah/TinyBERT_General_4L_312D",
        num_labels=len(TARGET_EMOTIONS),
        id2label={i: e for i, e in enumerate(TARGET_EMOTIONS)},
        label2id={e: i for i, e in enumerate(TARGET_EMOTIONS)},
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=2e-5)

    for _ in range(max(1, epochs)):
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            out.loss.backward()
            optim.step()
            optim.zero_grad()
        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                _ = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                )

    _ensure_dir(output_dir)
    model.save_pretrained(output_dir)
    train_ds.tokenizer.save_pretrained(output_dir)


def train_audio(
    audio_csv: str,
    output_dir: str,
    epochs: int = 8,
    batch_size: int = 32,
    data_fraction: float = 0.25,
) -> None:
    df = pd.read_csv(audio_csv)
    required = {"path", "label"}
    if not required.issubset(df.columns):
        raise ValueError("Audio csv must include columns: path,label")

    df = df[df["path"].notna() & df["label"].notna()].copy()
    df["label"] = df["label"].map(_norm_label)
    df = df[df["label"].isin(TARGET_EMOTIONS)]
    if df.empty:
        raise ValueError("No valid audio rows after label normalization.")

    frac = min(max(float(data_fraction), 0.01), 1.0)
    n_use = max(1, int(len(df) * frac))
    df = df.sample(n=n_use, random_state=42).reset_index(drop=True)
    print(f"  Using {len(df)} audio rows ({frac:.0%} of filtered data).")

    label_to_id = {e: i for i, e in enumerate(TARGET_EMOTIONS)}
    X, y = [], []
    for _, row in df.iterrows():
        if not os.path.exists(row["path"]):
            continue
        X.append(_mfcc_features(row["path"]))
        y.append(label_to_id[row["label"]])
    if not X:
        raise ValueError("No readable audio files found.")

    X_t = torch.tensor(np.vstack(X), dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    ds = torch.utils.data.TensorDataset(X_t, y_t)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = AudioEmotionMLP(in_features=26, num_classes=len(TARGET_EMOTIONS))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    crit = torch.nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for _ in range(max(1, epochs)):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            opt.zero_grad()

    _ensure_dir(output_dir)
    torch.save(model.cpu().state_dict(), os.path.join(output_dir, "model.pt"))
    with open(os.path.join(output_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(TARGET_EMOTIONS, f, indent=2)


def train_image(
    image_dir: str,
    output_dir: str,
    epochs: int = 3,
    batch_size: int = 16,
    data_fraction: float = 0.25,
) -> None:
    if not os.path.isdir(image_dir):
        raise ValueError("Image dataset folder not found.")
    tfm = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    full_ds = datasets.ImageFolder(image_dir, transform=tfm)
    if len(full_ds.classes) < 2:
        raise ValueError("Image dataset should have class subfolders.")
    frac = min(max(float(data_fraction), 0.01), 1.0)
    n_total = len(full_ds)
    n_use = max(1, int(n_total * frac))
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(n_total, generator=g).tolist()
    indices = perm[:n_use]
    ds = torch.utils.data.Subset(full_ds, indices)
    print(f"  Using {n_use} images ({frac:.0%} of {n_total} total).")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = torch.nn.Linear(in_features, len(full_ds.classes))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    crit = torch.nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    for _ in range(max(1, epochs)):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            opt.zero_grad()

    labels = [_norm_label(c) for c in full_ds.classes]
    _ensure_dir(output_dir)
    torch.save(model.cpu().state_dict(), os.path.join(output_dir, "model.pt"))
    with open(os.path.join(output_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train local moodIQ models from your own datasets.")
    parser.add_argument("--text-csv", default="data/go_emotions_dataset.csv")
    parser.add_argument("--audio-csv", default="data/audio_dataset.csv")
    parser.add_argument("--image-dir", default="data/image_dataset")
    parser.add_argument("--output-root", default="models")
    parser.add_argument("--text-epochs", type=int, default=1)
    parser.add_argument("--audio-epochs", type=int, default=8)
    parser.add_argument("--image-epochs", type=int, default=3)
    parser.add_argument(
        "--data-fraction",
        type=float,
        default=0.25,
        help="Use this fraction of each dataset (default 0.25 = quarter). Range 0.01–1.0.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain even if saved models already exist under --output-root.",
    )
    args = parser.parse_args()

    _ensure_dir(args.output_root)
    frac = min(max(float(args.data_fraction), 0.01), 1.0)

    if os.path.exists(args.text_csv):
        if _text_model_exists(args.output_root) and not args.force:
            print("Text model already exists at models/text_emotion — skipping (use --force to retrain).")
        else:
            print(f"Training text model from {args.text_csv}")
            train_text(
                args.text_csv,
                os.path.join(args.output_root, "text_emotion"),
                epochs=args.text_epochs,
                data_fraction=frac,
            )
    else:
        print(f"Skipped text: file not found -> {args.text_csv}")

    if os.path.exists(args.audio_csv):
        if _audio_model_exists(args.output_root) and not args.force:
            print("Audio model already exists at models/audio_emotion — skipping (use --force to retrain).")
        else:
            print(f"Training audio model from {args.audio_csv}")
            train_audio(
                args.audio_csv,
                os.path.join(args.output_root, "audio_emotion"),
                epochs=args.audio_epochs,
                data_fraction=frac,
            )
    else:
        print(f"Skipped audio: file not found -> {args.audio_csv}")

    if os.path.isdir(args.image_dir):
        if _image_model_exists(args.output_root) and not args.force:
            print("Image model already exists at models/image_emotion — skipping (use --force to retrain).")
        else:
            print(f"Training image model from {args.image_dir}")
            train_image(
                args.image_dir,
                os.path.join(args.output_root, "image_emotion"),
                epochs=args.image_epochs,
                data_fraction=frac,
            )
    else:
        print(f"Skipped image: folder not found -> {args.image_dir}")

    print("Done. Saved weights stay under ./models — Streamlit loads them automatically (no retraining on each run).")


if __name__ == "__main__":
    main()
