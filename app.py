from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Urdu Podcast Emotion Trends", layout="wide")
st.title("Urdu Podcast Emotion Trends")
st.write("Upload a CSV containing `start_s` and either `transcript` or `human_transcript`.")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "emotion_mlp_12c_minilm.pt"
ENCODER_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

EMOTION_LABELS = [
    "sad", "happy", "disgust", "surprise", "fear", "anger",
    "contempt", "sarcastic", "neutral", "excited", "sympathetic", "hopeful"
]


class EmotionMLP(nn.Module):
    def __init__(self, input_size=384, class_count=12):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, class_count),
        )

    def forward(self, values):
        return self.layers(values)


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            "Upload models/emotion_mlp_12c_minilm.pt to the GitHub repository."
        )

    encoder = SentenceTransformer(ENCODER_NAME, device="cpu")
    model = EmotionMLP()
    state_dict = torch.load(
        MODEL_PATH, map_location="cpu", weights_only=True
    )
    model.load_state_dict(state_dict)
    model.eval()
    return encoder, model


uploaded_file = st.file_uploader("Upload episode CSV", type=["csv"])

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read the CSV file: {exc}")
        st.stop()

    if data.empty:
        st.error("The uploaded CSV contains no clips.")
        st.stop()

    if "start_s" not in data.columns:
        st.error("Missing required column: start_s")
        st.stop()

    if "human_transcript" in data.columns:
        text_column = "human_transcript"
    elif "transcript" in data.columns:
        text_column = "transcript"
    else:
        st.error("Missing required column: transcript or human_transcript")
        st.stop()

    data["start_s"] = pd.to_numeric(data["start_s"], errors="coerce")
    if data["start_s"].isna().any() or (data["start_s"] < 0).any():
        st.error("The start_s column must contain valid non-negative numbers.")
        st.stop()

    texts = data[text_column].fillna("").astype(str).tolist()
    if not any(text.strip() for text in texts):
        st.error("The transcript column does not contain usable text.")
        st.stop()

    try:
        encoder, model = load_model()
    except Exception as exc:
        st.error(f"Could not load the model: {exc}")
        st.stop()

    progress = st.progress(0, text="Encoding transcript text...")
    vectors = encoder.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    progress.progress(70, text="Predicting emotions...")

    with torch.inference_mode():
        features = torch.as_tensor(vectors, dtype=torch.float32)
        logits = model(features)
        predicted_ids = logits.argmax(dim=1).cpu().numpy()

    output = data.copy()
    output["pred_emotion"] = [EMOTION_LABELS[int(i)] for i in predicted_ids]
    progress.progress(100, text="Complete")

    st.success(f"Successfully processed {len(output)} clips.")
    st.subheader("Emotion prediction for each clip")
    st.dataframe(output[["start_s", text_column, "pred_emotion"]], use_container_width=True)

    st.download_button(
        "Download predictions CSV",
        output.to_csv(index=False).encode("utf-8"),
        "emotion_predictions.csv",
        "text/csv",
    )

    output["bin5"] = (output["start_s"] // 300).astype(int)
    trend = output.groupby(["bin5", "pred_emotion"]).size().unstack(fill_value=0)
    trend = trend.div(trend.sum(axis=1), axis=0)

    st.subheader("Emotion trend (5-minute bins)")
    trend_fig, trend_ax = plt.subplots(figsize=(10, 4))
    trend.plot(ax=trend_ax, marker="o")
    trend_ax.set_xlabel("5-minute bin from episode start")
    trend_ax.set_ylabel("Share of clips")
    trend_ax.set_ylim(0, 1)
    st.pyplot(trend_fig)
    plt.close(trend_fig)

    st.subheader("Per-clip emotion timeline")
    timeline_fig, timeline_ax = plt.subplots(figsize=(10, 3))
    timeline_ax.scatter(output["start_s"] / 60, output["pred_emotion"], s=18)
    timeline_ax.set_xlabel("Minutes from episode start")
    timeline_ax.set_ylabel("Predicted emotion")
    st.pyplot(timeline_fig)
    plt.close(timeline_fig)

