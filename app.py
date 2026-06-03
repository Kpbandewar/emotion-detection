from __future__ import annotations

import os
import tempfile
from datetime import datetime
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database import get_all_data, get_recent_emotions, init_db, insert_emotion
from emotion_engine import get_audio_emotion, get_image_emotion, get_text_emotion, smart_fusion


EmotionResult = Tuple[str, float]
NEGATIVE_EMOTIONS = {"sad", "angry", "fear"}
POSITIVE_EMOTIONS = {"happy", "neutral"}


st.set_page_config(
    page_title="moodIQ",
    page_icon="🧠",
    layout="wide",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 10% 15%, rgba(120, 180, 255, 0.20) 0%, rgba(120, 180, 255, 0.0) 30%),
                radial-gradient(circle at 85% 12%, rgba(90, 220, 190, 0.16) 0%, rgba(90, 220, 190, 0.0) 28%),
                radial-gradient(circle at 70% 78%, rgba(160, 180, 255, 0.15) 0%, rgba(160, 180, 255, 0.0) 30%),
                linear-gradient(180deg, #f7f8fa 0%, #eceff3 52%, #f1f3f6 100%);
            color: #17324d;
        }
        [data-testid="stAppViewContainer"] {
            background: transparent !important;
        }
        [data-testid="stHeader"] {
            background: rgba(247, 248, 250, 0.9) !important;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f6fbff 0%, #edf6ff 100%) !important;
            border-right: 1px solid #cde4ff;
        }
        [data-testid="stSidebar"] > div:first-child,
        [data-testid="stSidebarContent"] {
            background: transparent !important;
        }
        [data-testid="stSidebar"] * {
            color: #1e4f86 !important;
        }
        [data-testid="stMainBlockContainer"] {
            background: transparent !important;
        }
        /* Global 3D headline style */
        h1, h2, h3, h4, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
            color: #1b5fa6 !important;
            letter-spacing: 0.3px;
            text-shadow:
                0 1px 0 #ffffff,
                0 2px 0 #d7ebff,
                0 3px 0 #c2e0ff,
                0 6px 12px rgba(21, 79, 142, 0.30);
        }
        .hero-card, .glass-card {
            background: linear-gradient(135deg, rgba(255,255,255,0.82), rgba(224,241,255,0.62));
            border: 1px solid rgba(136, 190, 255, 0.35);
            border-radius: 22px;
            padding: 1.2rem;
            box-shadow: 0 14px 34px rgba(45, 104, 176, 0.16);
            backdrop-filter: blur(8px);
            transition: all 0.3s ease;
        }
        .hero-card:hover, .glass-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 18px 36px rgba(45, 104, 176, 0.20);
        }
        .feature-card {
            background: linear-gradient(145deg, #ffffffdd, #eaf4ffcc);
            border-radius: 18px;
            border: 1px solid #c4e1ff;
            padding: 1rem;
            box-shadow: 0 12px 24px rgba(88, 132, 175, 0.18);
            animation: slideUp 0.7s ease;
            min-height: 170px;
        }
        /* Shadowed input sections for Text/Audio/Image pages */
        .stTextArea textarea,
        .stTextInput input,
        .stFileUploader,
        .stAudioInput,
        .stCameraInput,
        [data-testid="stFileUploaderDropzone"] {
            border-radius: 12px !important;
            border: 1px solid #b6d9ff !important;
            box-shadow: 0 8px 18px rgba(39, 108, 184, 0.18), inset 0 1px 0 rgba(255,255,255,0.85) !important;
            background: linear-gradient(160deg, #ffffff 0%, #eff7ff 100%) !important;
        }
        .stTextArea textarea,
        .stTextArea textarea::placeholder,
        .stTextInput input,
        .stTextInput input::placeholder {
            color: #000000 !important;
            -webkit-text-fill-color: #000000 !important;
            opacity: 1 !important;
        }
        .stTextArea textarea:focus,
        .stTextInput input:focus {
            border-color: #5aa8ff !important;
            box-shadow: 0 10px 20px rgba(39, 108, 184, 0.24), 0 0 0 1px #5aa8ff !important;
        }
        .stButton button {
            border-radius: 12px !important;
            border: 1px solid #4a9cf7 !important;
            background: linear-gradient(165deg, #7fc1ff 0%, #3d96ff 100%) !important;
            color: #ffffff !important;
            box-shadow: 0 10px 18px rgba(29, 97, 176, 0.32), inset 0 1px 0 rgba(255,255,255,0.35) !important;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .stButton button:hover {
            transform: translateY(-2px);
            box-shadow: 0 14px 22px rgba(29, 97, 176, 0.38), inset 0 1px 0 rgba(255,255,255,0.45) !important;
        }
        div[data-testid="stAudio"] audio {
            width: 100%;
            border-radius: 12px;
            box-shadow: 0 8px 18px rgba(39, 108, 184, 0.2);
        }
        .detector-title {
            background: linear-gradient(90deg, #2188ff, #22a4ff);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
            font-size: 2rem;
            font-weight: 800;
        }
        .emotion-text {
            font-size: 2.2rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }
        .emoji-float {
            display: inline-block;
            font-size: 2.2rem;
            animation: float 2.5s ease-in-out infinite;
            margin-right: 8px;
        }
        .mood-msg {
            border-left: 4px solid #42a5ff;
            padding: 0.8rem 1rem;
            background: #f1f8ff;
            border-radius: 10px;
        }
        .orb-wrap {
            display: flex;
            gap: 14px;
            margin-top: 8px;
            margin-bottom: 10px;
        }
        .orb {
            width: 48px;
            height: 48px;
            border-radius: 50%;
            background: radial-gradient(circle at 30% 30%, #d8f1ff 0%, #7cc4ff 42%, #3f95ff 100%);
            box-shadow: inset -8px -8px 16px rgba(0,0,0,0.15), 0 10px 18px rgba(45, 104, 176, 0.35);
            animation: float 2.8s ease-in-out infinite;
        }
        .orb:nth-child(2) { animation-delay: 0.4s; }
        .orb:nth-child(3) { animation-delay: 0.9s; }
        .pulse {
            animation: pulse 1.8s infinite;
        }
        .floating-ui-layer {
            position: fixed;
            inset: 0;
            pointer-events: none;
            z-index: 0;
        }
        .float-chip {
            position: absolute;
            font-size: 1.6rem;
            opacity: 0.24;
            animation: floatY 6s ease-in-out infinite;
            filter: drop-shadow(0 4px 8px rgba(0, 0, 0, 0.10));
        }
        .float-chip.c1 { left: 6%; top: 18%; animation-delay: 0s; }
        .float-chip.c2 { right: 8%; top: 24%; animation-delay: 1.1s; }
        .float-chip.c3 { left: 10%; bottom: 14%; animation-delay: 2.1s; }
        .float-chip.c4 { right: 12%; bottom: 18%; animation-delay: 3.0s; }
        .float-chip.c5 { left: 46%; top: 10%; animation-delay: 1.8s; }
        .float-chip.c6 { left: 52%; bottom: 8%; animation-delay: 2.7s; }
        .float-chip.c7 { left: 18%; top: 38%; animation-delay: 0.8s; }
        .float-chip.c8 { right: 20%; top: 42%; animation-delay: 1.6s; }
        .float-chip.c9 { left: 34%; bottom: 20%; animation-delay: 2.4s; }
        .float-chip.c10 { right: 30%; bottom: 26%; animation-delay: 3.2s; }
        .float-chip.c11 { left: 62%; top: 30%; animation-delay: 0.5s; }
        .float-chip.c12 { left: 74%; bottom: 12%; animation-delay: 2.9s; }
        .float-chip.c13 { left: 26%; top: 12%; animation-delay: 1.9s; }
        .float-chip.c14 { right: 6%; top: 60%; animation-delay: 1.2s; }
        .float-chip.c15 { left: 8%; top: 62%; animation-delay: 2.2s; }
        .float-chip.c16 { right: 42%; top: 14%; animation-delay: 3.4s; }
        @keyframes floatY {
            0% { transform: translateY(0px) rotate(0deg); }
            50% { transform: translateY(-12px) rotate(3deg); }
            100% { transform: translateY(0px) rotate(0deg); }
        }
        /* Sidebar navigation: square 3D tiles instead of radio circles */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: linear-gradient(160deg, #ffffff 0%, #dceeff 100%);
            border: 1px solid #9fcbff;
            border-radius: 12px;
            margin-bottom: 10px;
            padding: 10px 12px;
            box-shadow: 0 6px 14px rgba(31, 106, 188, 0.22), inset 0 1px 0 rgba(255,255,255,0.9);
            transition: all 0.2s ease;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 18px rgba(31, 106, 188, 0.28), inset 0 1px 0 rgba(255,255,255,0.95);
            border-color: #71b2ff;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-selected="true"] {
            background: linear-gradient(160deg, #8bc4ff 0%, #4b9fff 100%);
            border-color: #2d84e8;
            box-shadow: 0 10px 20px rgba(24, 91, 170, 0.35), inset 0 1px 0 rgba(255,255,255,0.35);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-selected="true"] p {
            color: #ffffff !important;
            font-weight: 700;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none; /* hide default circular radio control */
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
            margin: 0;
            color: #1e4f86;
            font-weight: 600;
        }
        @keyframes float {
            0% { transform: translateY(0px); }
            50% { transform: translateY(-8px); }
            100% { transform: translateY(0px); }
        }
        @keyframes pulse {
            0% { transform: scale(1); opacity: 1; }
            50% { transform: scale(1.08); opacity: 0.86; }
            100% { transform: scale(1); opacity: 1; }
        }
        @keyframes slideUp {
            from { opacity: 0; transform: translateY(12px); }
            to { opacity: 1; transform: translateY(0px); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_floating_ui() -> None:
    # Safe floating layer: no pseudo elements or advanced masking.
    st.markdown(
        """
        <div class="floating-ui-layer">
            <span class="float-chip c1">✨</span>
            <span class="float-chip c2">💙</span>
            <span class="float-chip c3">😊</span>
            <span class="float-chip c4">🚀</span>
            <span class="float-chip c5">🌿</span>
            <span class="float-chip c6">📊</span>
            <span class="float-chip c7">😀</span>
            <span class="float-chip c8">😔</span>
            <span class="float-chip c9">😡</span>
            <span class="float-chip c10">😨</span>
            <span class="float-chip c11">🤝</span>
            <span class="float-chip c12">💡</span>
            <span class="float-chip c13">🎯</span>
            <span class="float-chip c14">🧠</span>
            <span class="float-chip c15">☕</span>
            <span class="float-chip c16">📈</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def emotion_ui_pack(emotion: str) -> Dict[str, str]:
    data = {
        "happy": {
            "emoji": "😄",
            "task": "creative work 🚀",
            "message": "You are in a great mood today! Perfect time to innovate.",
            "color": "#8de1b0",
        },
        "neutral": {
            "emoji": "🙂",
            "task": "analytical work 📊",
            "message": "Steady and balanced. Great time for focused execution.",
            "color": "#9ed4ff",
        },
        "sad": {
            "emoji": "😔",
            "task": "light tasks 🌿",
            "message": "Take things slow. Small steps are okay.",
            "color": "#a5b9ff",
        },
        "angry": {
            "emoji": "😠",
            "task": "take a break ☕",
            "message": "Pause and reset. You will feel better soon.",
            "color": "#ffb0a7",
        },
        "fear": {
            "emoji": "😟",
            "task": "guided work 🤝",
            "message": "You are not alone. Follow a clear plan and keep moving.",
            "color": "#ffd89f",
        },
        "uncertain": {
            "emoji": "🤔",
            "task": "short planning sprint 📝",
            "message": "Signal is mixed. Recheck with a clearer input.",
            "color": "#e6e6e6",
        },
        "no_face": {
            "emoji": "🫥",
            "task": "retry image capture 📷",
            "message": "No face was detected. Try another angle or brighter light.",
            "color": "#e6e6e6",
        },
    }
    return data.get(emotion, data["uncertain"])


def save_uploaded_file(uploaded_file) -> Optional[str]:
    if uploaded_file is None:
        return None
    suffix = os.path.splitext(uploaded_file.name)[1]
    if not suffix:
        file_type = str(getattr(uploaded_file, "type", "")).lower()
        if "wav" in file_type:
            suffix = ".wav"
        elif "mpeg" in file_type or "mp3" in file_type:
            suffix = ".mp3"
        elif "ogg" in file_type:
            suffix = ".ogg"
        elif "m4a" in file_type or "mp4" in file_type:
            suffix = ".m4a"
        elif file_type.startswith("audio/"):
            suffix = ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return tmp.name


def get_microphone_audio():
    # Primary recorder for newer Streamlit versions.
    if hasattr(st, "audio_input"):
        return st.audio_input("Record through microphone")

    # Fallback recorder via community component.
    try:
        from streamlit_mic_recorder import mic_recorder  # noqa: WPS433

        audio_data = mic_recorder(
            start_prompt="Start recording",
            stop_prompt="Stop recording",
            just_once=False,
            key="mic_recorder_component",
        )
        if audio_data and isinstance(audio_data, dict) and audio_data.get("bytes"):
            st.session_state["mic_audio_bytes"] = audio_data["bytes"]

        mic_bytes = st.session_state.get("mic_audio_bytes")
        if mic_bytes:
            class _MicAudio:
                name = "mic_recording.wav"

                def __init__(self, data: bytes):
                    self._data = data

                def getbuffer(self):
                    return memoryview(self._data)

                def read(self):
                    return self._data

            return _MicAudio(mic_bytes)
    except Exception:
        st.info("Microphone recorder component not available. Install `streamlit-mic-recorder`.")
    return None


def extract_video_frame(video_path: str) -> Optional[str]:
    cap = cv2.VideoCapture(video_path)
    success, frame = cap.read()
    cap.release()
    if not success or frame is None:
        return None
    out_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg").name
    cv2.imwrite(out_file, frame)
    return out_file


def calc_positive_streak(recent_df: pd.DataFrame) -> int:
    streak = 0
    for emotion in recent_df["emotion"].tolist():
        if emotion in POSITIVE_EMOTIONS:
            streak += 1
        else:
            break
    return streak


def build_meter(value: float, title: str, color: str = "#7fd9a9"):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": ""},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "bgcolor": "white",
                "steps": [
                    {"range": [0, 35], "color": "#ffd3d3"},
                    {"range": [35, 70], "color": "#ffeab6"},
                    {"range": [70, 100], "color": "#cdf5da"},
                ],
            },
            title={"text": title},
        )
    )
    fig.update_layout(height=260, margin=dict(l=15, r=15, t=40, b=15))
    return fig


def home_page():
    st.markdown(
        """
        <div class="hero-card">
            <h1>moodIQ 🧠</h1>
            <p>AI-powered emotional intelligence assistant for individuals and teams.
            Detect mood from text, audio, and visuals, then turn emotions into action.</p>
            <div class="orb-wrap">
                <div class="orb"></div>
                <div class="orb"></div>
                <div class="orb"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="feature-card">
                <h4>🎯 Smart Fusion</h4>
                <p>Combines text, audio, and image signals with confidence-aware weighting.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="feature-card">
                <h4>📈 Instant Analytics</h4>
                <p>Bar, pie, and mood meter visualizations generated immediately after analysis.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="feature-card">
                <h4>🤝 Team Insights</h4>
                <p>Track trends, stress load, and top support-needing employees in one dashboard.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def _render_detection_output(
    employee_id: str,
    final_emotion: str,
    final_conf: float,
    sources: Dict[str, float],
    modality_emotions: Optional[Dict[str, str]] = None,
) -> None:
    insert_emotion(employee_id.strip(), final_emotion, float(final_conf))
    ui = emotion_ui_pack(final_emotion)
    st.markdown("---")
    st.markdown(
        f"""
        <div class="glass-card pulse" style="border-top: 6px solid {ui["color"]};">
            <div class="emotion-text">
                <span class="emoji-float">{ui["emoji"]}</span> {final_emotion.upper()}
            </div>
            <p><b>Confidence:</b> {final_conf:.2f}</p>
            <p><b>Recommended task:</b> {ui["task"]}</p>
            <div class="mood-msg">{ui["message"]}</div>
            <div class="orb-wrap">
                <div class="orb"></div>
                <div class="orb"></div>
                <div class="orb"></div>
            </div>
            <p style="margin-top:0.3rem;">{ui["emoji"]} {ui["emoji"]} {ui["emoji"]} &nbsp; <span class="emoji-float">✨</span></p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(max(final_conf, 0.0), 1.0))
    st.subheader("Mini Analytics")
    intensity_df = pd.DataFrame(
        {"source": list(sources.keys()), "intensity": [round(v * 100, 2) for v in sources.values()]}
    )
    pie_df = pd.DataFrame(
        {
            "emotion": list((modality_emotions or {}).values()) + [final_emotion]
        }
    )
    pie_df = pie_df.groupby("emotion").size().reset_index(name="count")

    c1, c2, c3 = st.columns(3)
    with c1:
        bar = px.bar(intensity_df, x="source", y="intensity", color="source", title="Emotion Intensity by Input")
        bar.update_layout(height=280)
        st.plotly_chart(bar, use_container_width=True)
    with c2:
        pie = px.pie(pie_df, names="emotion", values="count", title="Emotion Distribution")
        pie.update_layout(height=280)
        st.plotly_chart(pie, use_container_width=True)
    with c3:
        st.plotly_chart(build_meter(final_conf * 100, "Mood Meter", color="#3d9bff"), use_container_width=True)

    mood_score = int(np.clip(final_conf * 100, 0, 100))
    recent = get_recent_emotions(employee_id.strip())
    recent_df = pd.DataFrame(recent, columns=["id", "employee_id", "emotion", "confidence", "timestamp"])
    neg_count = int((recent_df["emotion"].isin(list(NEGATIVE_EMOTIONS))).sum()) if not recent_df.empty else 0
    streak = calc_positive_streak(recent_df) if not recent_df.empty else 0

    st.subheader("Gen Z Features")
    g1, g2, g3 = st.columns(3)
    g1.metric("Mood Score", mood_score)
    g2.metric("Positive Streak", f"{streak} sessions")
    micro_action = {
        "happy": "Try a 20-min idea sprint with upbeat music.",
        "neutral": "Time-block one deep work task now.",
        "sad": "Do one easy win task and hydrate.",
        "angry": "Take a 5-minute breath + walk reset.",
        "fear": "Break work into 3 tiny guided steps.",
        "uncertain": "Re-run after a clearer input sample.",
    }.get(final_emotion, "Take a short reset and review priorities.")
    g3.metric("Micro-action", "Ready")
    st.info(f"Suggestion: {micro_action}")

    st.subheader("Stress Detection")
    st.dataframe(recent_df[["emotion", "confidence", "timestamp"]] if not recent_df.empty else pd.DataFrame())
    if neg_count >= 3:
        st.error("Stress alert: 3 or more negative emotions in the last 5 checks.")


def text_detection_page():
    st.markdown('<div class="detector-title">Text Emotion Detection</div>', unsafe_allow_html=True)
    employee_id = st.text_input("Employee ID", placeholder="e.g., EMP-102", key="text_emp")
    text_input = st.text_area("Large Text Input", height=220, placeholder="Type how you feel...", key="text_box")
    analyze = st.button("Analyze Text", type="primary", use_container_width=True)
    if not analyze:
        return
    if not employee_id.strip():
        st.error("Please enter an Employee ID before analyzing.")
        return
    if not text_input.strip():
        st.warning("No text provided.")
        return

    text_result = get_text_emotion(text_input)
    final_emotion, final_conf = smart_fusion(text_result=text_result)
    sources = {"Text": text_result[1] if text_result else 0.0, "Audio": 0.0, "Image": 0.0}
    modality_emotions = {"Text": text_result[0]} if text_result else {}
    _render_detection_output(employee_id, final_emotion, final_conf, sources, modality_emotions)


def audio_detection_page():
    st.markdown('<div class="detector-title">Audio Emotion Detection</div>', unsafe_allow_html=True)
    employee_id = st.text_input("Employee ID", placeholder="e.g., EMP-102", key="audio_emp")
    audio_upload = st.file_uploader("Upload audio", type=["wav", "mp3", "m4a", "ogg"], key="audio_upl")
    audio_record = get_microphone_audio()
    if audio_record is not None and hasattr(audio_record, "read"):
        st.audio(audio_record.read(), format="audio/wav")
    analyze = st.button("Analyze Audio", type="primary", use_container_width=True)
    if not analyze:
        return
    if not employee_id.strip():
        st.error("Please enter an Employee ID before analyzing.")
        return
    if audio_upload is None and audio_record is None:
        st.warning("No audio input provided.")
        return

    # Prefer uploaded file if provided, otherwise use recorded clip.
    audio_source = audio_upload if audio_upload is not None else audio_record
    audio_path = save_uploaded_file(audio_source)
    if not audio_path:
        st.error("Invalid audio file.")
        return
    audio_result = get_audio_emotion(audio_path)
    final_emotion, final_conf = smart_fusion(audio_result=audio_result)
    sources = {"Text": 0.0, "Audio": audio_result[1] if audio_result else 0.0, "Image": 0.0}
    modality_emotions = {"Audio": audio_result[0]} if audio_result else {}
    _render_detection_output(employee_id, final_emotion, final_conf, sources, modality_emotions)


def image_detection_page():
    st.markdown('<div class="detector-title">Image Emotion Detection</div>', unsafe_allow_html=True)
    employee_id = st.text_input("Employee ID", placeholder="e.g., EMP-102", key="img_emp")
    image_upload = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"], key="img_upl")
    camera_capture = st.camera_input("Capture from camera")
    video_upload = st.file_uploader("Upload video", type=["mp4", "mov", "avi"], key="img_vid")
    analyze = st.button("Analyze Image / Video", type="primary", use_container_width=True)
    if not analyze:
        return
    if not employee_id.strip():
        st.error("Please enter an Employee ID before analyzing.")
        return
    if not any([image_upload, camera_capture, video_upload]):
        st.warning("No image/video input provided.")
        return

    image_path = None
    if camera_capture is not None:
        image_path = save_uploaded_file(camera_capture)
    elif image_upload is not None:
        image_path = save_uploaded_file(image_upload)
    elif video_upload is not None:
        video_path = save_uploaded_file(video_upload)
        image_path = extract_video_frame(video_path) if video_path else None

    if not image_path:
        st.error("Invalid image/video file.")
        return
    image_result = get_image_emotion(image_path)
    if image_result and image_result[0] == "no_face":
        st.warning("No face detected in image/video frame.")
    if image_result is None:
        st.info("Image model unavailable or could not process this file.")
    final_emotion, final_conf = smart_fusion(image_result=image_result)
    sources = {"Text": 0.0, "Audio": 0.0, "Image": image_result[1] if image_result else 0.0}
    modality_emotions = {"Image": image_result[0]} if image_result else {}
    _render_detection_output(employee_id, final_emotion, final_conf, sources, modality_emotions)


def dashboard_page():
    st.title("Team Analytics Dashboard")
    records = get_all_data()
    if not records:
        st.info("No data available yet. Run analyses from the Emotion Detection page.")
        return

    df = pd.DataFrame(records, columns=["id", "employee_id", "emotion", "confidence", "timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    df = df.sort_values("timestamp")

    d1, d2 = st.columns(2)
    with d1:
        emo_count = df["emotion"].value_counts().reset_index()
        emo_count.columns = ["emotion", "count"]
        pie = px.pie(emo_count, names="emotion", values="count", title="Emotion Distribution")
        st.plotly_chart(pie, use_container_width=True)
    with d2:
        trend = df.groupby([pd.Grouper(key="timestamp", freq="D"), "emotion"]).size().reset_index(name="count")
        line = px.line(trend, x="timestamp", y="count", color="emotion", title="Mood Trend Over Time")
        st.plotly_chart(line, use_container_width=True)

    stress_ratio = float((df["emotion"].isin(list(NEGATIVE_EMOTIONS))).mean() * 100)
    st.plotly_chart(build_meter(stress_ratio, "Team Stress Gauge", color="#2b8dff"), use_container_width=True)

    st.subheader("Employee-wise Table")
    emp_stats = (
        df.groupby("employee_id")
        .agg(
            total_checks=("id", "count"),
            avg_confidence=("confidence", "mean"),
            negative_count=("emotion", lambda x: int(np.sum(x.isin(list(NEGATIVE_EMOTIONS))))),
        )
        .reset_index()
    )
    emp_stats["avg_confidence"] = emp_stats["avg_confidence"].round(2)
    st.dataframe(emp_stats, use_container_width=True)

    st.subheader("Top Stressed Employees")
    top_stressed = emp_stats.sort_values(["negative_count", "avg_confidence"], ascending=[False, True]).head(5)
    st.dataframe(top_stressed, use_container_width=True)


def main():
    inject_styles()
    render_floating_ui()
    init_db()
    st.sidebar.title("Navigation")
    st.sidebar.markdown("😀 😊 😔 😡 😨 🤝 🌿 ☕ 💙 ✨ 🧠 🚀 📊 📈 🎯 💡")
    page = st.sidebar.radio(
        "Go to",
        [
            "🏠 Home ✨",
            "📝😀 Text Detection",
            "🎤😊 Audio Detection",
            "📷🧠 Image Detection",
            "📊🚀 Dashboard",
        ],
    )

    if page == "🏠 Home ✨":
        home_page()
    elif page == "📝😀 Text Detection":
        text_detection_page()
    elif page == "🎤😊 Audio Detection":
        audio_detection_page()
    elif page == "📷🧠 Image Detection":
        image_detection_page()
    else:
        dashboard_page()


if __name__ == "__main__":
    main()
