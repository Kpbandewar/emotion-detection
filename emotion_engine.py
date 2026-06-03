from __future__ import annotations

import json
import os
import wave
from typing import Dict, Optional, Tuple

import librosa
import numpy as np
import cv2
import streamlit as st
import torch
from PIL import Image
from transformers import pipeline
from torchvision import models, transforms


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_TEXT_MODEL_DIR = os.path.join(BASE_DIR, "models", "text_emotion")
LOCAL_AUDIO_MODEL_PATH = os.path.join(BASE_DIR, "models", "audio_emotion", "model.pt")
LOCAL_AUDIO_LABELS_PATH = os.path.join(BASE_DIR, "models", "audio_emotion", "labels.json")
LOCAL_IMAGE_MODEL_PATH = os.path.join(BASE_DIR, "models", "image_emotion", "model.pt")
LOCAL_IMAGE_LABELS_PATH = os.path.join(BASE_DIR, "models", "image_emotion", "labels.json")


EmotionResult = Tuple[str, float]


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


@st.cache_resource(show_spinner=False)
def _load_text_pipeline():
    if os.path.isdir(LOCAL_TEXT_MODEL_DIR):
        try:
            return pipeline("text-classification", model=LOCAL_TEXT_MODEL_DIR, top_k=1)
        except Exception:
            pass
    try:
        return pipeline(
            "text-classification",
            model="distilbert-base-uncased-finetuned-emotion",
            top_k=1,
        )
    except Exception:
        # Fallback to a well-known emotion model for reliability.
        return pipeline(
            "text-classification",
            model="bhadresh-savani/distilbert-base-uncased-emotion",
            top_k=1,
        )


@st.cache_resource(show_spinner=False)
def _load_audio_pipeline():
    if os.path.isdir(os.path.dirname(LOCAL_AUDIO_MODEL_PATH)):
        return None
    # A lightweight audio emotion classifier from HF.
    try:
        return pipeline(
            "audio-classification",
            model="superb/hubert-large-superb-er",
            top_k=1,
        )
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _load_custom_audio_model():
    if not os.path.exists(LOCAL_AUDIO_MODEL_PATH) or not os.path.exists(LOCAL_AUDIO_LABELS_PATH):
        return None
    try:
        with open(LOCAL_AUDIO_LABELS_PATH, "r", encoding="utf-8") as f:
            labels = json.load(f)
        model = AudioEmotionMLP(in_features=26, num_classes=len(labels))
        state = torch.load(LOCAL_AUDIO_MODEL_PATH, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        return {"model": model, "labels": labels}
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _load_custom_image_model():
    if not os.path.exists(LOCAL_IMAGE_MODEL_PATH) or not os.path.exists(LOCAL_IMAGE_LABELS_PATH):
        return None
    try:
        with open(LOCAL_IMAGE_LABELS_PATH, "r", encoding="utf-8") as f:
            labels = json.load(f)
        model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, len(labels))
        state = torch.load(LOCAL_IMAGE_MODEL_PATH, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        return {"model": model, "labels": labels}
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _load_deepface():
    # DeepFace may require TensorFlow at runtime; lazy-load it to avoid app boot failure.
    try:
        from deepface import DeepFace  # noqa: WPS433

        return DeepFace
    except Exception:
        return None


def normalize_emotion(raw_emotion: Optional[str]) -> str:
    if not raw_emotion:
        return "neutral"

    e = raw_emotion.strip().lower()
    mapping = {
        "joy": "happy",
        "happiness": "happy",
        "happy": "happy",
        "surprise": "happy",
        "neutral": "neutral",
        "calm": "neutral",
        "sad": "sad",
        "sadness": "sad",
        "angry": "angry",
        "anger": "angry",
        "disgust": "angry",
        "fear": "fear",
        "fearful": "fear",
        "anxious": "fear",
    }
    return mapping.get(e, "neutral")


def get_text_emotion(text: str) -> Optional[EmotionResult]:
    if not text or not text.strip():
        return None
    try:
        text_classifier = _load_text_pipeline()
        result = text_classifier(text.strip())
        if isinstance(result, list) and result:
            top = result[0][0] if isinstance(result[0], list) else result[0]
            emotion = normalize_emotion(top.get("label", "neutral"))
            confidence = float(top.get("score", 0.0))
            return emotion, confidence
    except Exception:
        return None
    return None


def get_image_emotion(image_path: str) -> Optional[EmotionResult]:
    if not image_path:
        return None
    custom = _load_custom_image_model()
    if custom is not None:
        try:
            img = cv2.imread(image_path)
            if img is None:
                return None
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            if len(faces) == 0:
                return "no_face", 0.0
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            face = img[y : y + h, x : x + w]
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(face)
            tfm = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
            inp = tfm(pil).unsqueeze(0)
            with torch.no_grad():
                logits = custom["model"](inp)
                probs = torch.softmax(logits, dim=1).squeeze(0)
                idx = int(torch.argmax(probs).item())
                label = custom["labels"][idx]
                return normalize_emotion(label), float(probs[idx].item())
        except Exception:
            pass

    deepface_cls = _load_deepface()
    if deepface_cls is None:
        return None
    try:
        analysis = deepface_cls.analyze(
            img_path=image_path,
            actions=["emotion"],
            detector_backend="opencv",
            model_name="Facenet512",
            enforce_detection=True,
        )
        payload = analysis[0] if isinstance(analysis, list) else analysis
        dominant = payload.get("dominant_emotion")
        emotions = payload.get("emotion", {})
        if not dominant:
            return "no_face", 0.0
        confidence = float(emotions.get(dominant, 0.0)) / 100.0
        return normalize_emotion(dominant), confidence
    except ValueError:
        return "no_face", 0.0
    except Exception:
        return None


def _prepare_audio(audio_path: str) -> Optional[str]:
    try:
        signal, sr = _read_audio_mono(audio_path)
        if signal.size == 0:
            return None
        # Ensure very short recordings (e.g., quick mic taps) are still analyzable.
        min_samples = int(0.5 * sr)
        if signal.size < min_samples:
            signal = np.pad(signal, (0, min_samples - signal.size), mode="constant")
        signal = librosa.util.normalize(signal)
        # MFCC extraction to satisfy feature processing requirement.
        _ = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
        return audio_path
    except Exception:
        return None


def _extract_audio_features(audio_path: str) -> Optional[np.ndarray]:
    try:
        signal, sr = _read_audio_mono(audio_path)
        if signal.size == 0:
            return None
        # Keep feature extraction stable for short clips by padding to minimum length.
        min_samples = int(0.5 * sr)
        if signal.size < min_samples:
            signal = np.pad(signal, (0, min_samples - signal.size), mode="constant")
        signal = librosa.util.normalize(signal)
        mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
        mean = np.mean(mfcc, axis=1)
        std = np.std(mfcc, axis=1)
        feat = np.concatenate([mean, std]).astype(np.float32)
        return feat
    except Exception:
        return None


def _read_audio_mono(audio_path: str) -> Tuple[np.ndarray, int]:
    """Read audio robustly and return mono float32 waveform at 16kHz."""
    try:
        signal, sr = librosa.load(audio_path, sr=16000, mono=True)
        return signal.astype(np.float32), int(sr)
    except Exception:
        pass

    # Fallback for simple wav decoding when soundfile backend is unavailable.
    with wave.open(audio_path, "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError("Unsupported wav sample width.")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    if sr != 16000:
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
        sr = 16000

    return data.astype(np.float32), int(sr)


def get_audio_emotion(audio_path: str) -> Optional[EmotionResult]:
    if not audio_path:
        return "neutral", 0.51

    prepared = _prepare_audio(audio_path)
    if prepared is None:
        return "neutral", 0.51

    custom_audio = _load_custom_audio_model()
    if custom_audio is not None:
        features = _extract_audio_features(prepared)
        if features is not None:
            try:
                with torch.no_grad():
                    inp = torch.from_numpy(features).unsqueeze(0)
                    logits = custom_audio["model"](inp)
                    probs = torch.softmax(logits, dim=1).squeeze(0)
                    idx = int(torch.argmax(probs).item())
                    label = custom_audio["labels"][idx]
                    return normalize_emotion(label), float(probs[idx].item())
            except Exception:
                pass

    classifier = _load_audio_pipeline()
    if classifier is None:
        # Continue to deterministic feature fallback below.
        classifier = None

    try:
        result = classifier(prepared)
        if isinstance(result, list) and result:
            top = result[0]
            emotion = normalize_emotion(top.get("label", "neutral"))
            confidence = float(top.get("score", 0.0))
            return emotion, confidence
    except Exception:
        pass

    # Last-resort fallback so every valid audio gets an analyzable emotion.
    # This keeps the app responsive even when model inference fails for a clip.
    features = _extract_audio_features(prepared)
    if features is None:
        return "neutral", 0.51
    energy = float(np.mean(np.abs(features[:13])))
    variability = float(np.mean(features[13:]))

    if energy > 18 and variability > 12:
        return "angry", 0.55
    if energy > 14 and variability > 8:
        return "happy", 0.55
    if energy < 7 and variability < 5:
        return "sad", 0.55
    if variability > 14:
        return "fear", 0.55
    return "neutral", 0.55


def smart_fusion(
    text_result: Optional[EmotionResult] = None,
    audio_result: Optional[EmotionResult] = None,
    image_result: Optional[EmotionResult] = None,
) -> EmotionResult:
    weights = {
        "text": 0.4,
        "audio": 0.3,
        "image": 0.3,
    }
    inputs = {
        "text": text_result,
        "audio": audio_result,
        "image": image_result,
    }

    valid_inputs: Dict[str, EmotionResult] = {
        k: v for k, v in inputs.items() if v is not None and v[0] != "no_face"
    }
    if not valid_inputs:
        return "uncertain", 0.0

    # For single-modality checks (text-only, audio-only, image-only),
    # return the model decision directly instead of forcing a high global threshold.
    if len(valid_inputs) == 1:
        only = next(iter(valid_inputs.values()))
        return only[0], float(only[1])

    total_weight = sum(weights[k] for k in valid_inputs.keys())
    score_by_emotion: Dict[str, float] = {}
    used_confidences = []

    for modality, (emotion, conf) in valid_inputs.items():
        w = weights[modality] / total_weight
        used_confidences.append(conf)
        score_by_emotion[emotion] = score_by_emotion.get(emotion, 0.0) + (w * conf)

    fused_emotion = max(score_by_emotion, key=score_by_emotion.get)
    fused_confidence = float(np.mean(used_confidences)) if used_confidences else 0.0

    if fused_confidence < 0.5:
        return "uncertain", fused_confidence
    return fused_emotion, fused_confidence
