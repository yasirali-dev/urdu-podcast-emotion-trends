
import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Urdu Podcast Emotion Trends", layout="wide")
st.title("Urdu Podcast Emotion Trends")
st.write("Upload a CSV with start_s and transcript or human_transcript.")

class EmotionMLP(nn.Module):
    def __init__(self, inputSize=384, classCount=12):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(inputSize, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, classCount)
        )

    def forward(self, values):
        return self.layers(values)

emotionLabels = [
    "sad", "happy", "disgust", "surprise", "fear", "anger",
    "contempt", "sarcastic", "neutral", "excited", "sympathetic", "hopeful"
]

@st.cache_resource
def loadModel():
    encoder = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device="cpu"
    )
    model = EmotionMLP()
    model.load_state_dict(
        torch.load("models/emotion_mlp_12c_minilm.pt", map_location="cpu")
    )
    model.eval()
    return encoder, model

uploadedFile = st.file_uploader("Upload episode CSV", type=["csv"])

if uploadedFile is not None:
    dataFrame = pd.read_csv(uploadedFile)

    if dataFrame.empty:
        st.error("The uploaded CSV contains no clips.")
        st.stop()

    if "human_transcript" in dataFrame.columns:
        textCol = "human_transcript"
    elif "transcript" in dataFrame.columns:
        textCol = "transcript"
    else:
        textCol = None

    missingCols = []
    if "start_s" not in dataFrame.columns:
        missingCols.append("start_s")
    if textCol is None:
        missingCols.append("transcript or human_transcript")

    if missingCols:
        st.error("Missing required column(s): " + ", ".join(missingCols))
        st.stop()

    dataFrame["start_s"] = pd.to_numeric(
        dataFrame["start_s"], errors="coerce"
    )
    if dataFrame["start_s"].isna().any():
        st.error("The start_s column must contain valid numbers.")
        st.stop()
    if (dataFrame["start_s"] < 0).any():
        st.error("The start_s values cannot be negative.")
        st.stop()

    textList = dataFrame[textCol].fillna("").astype(str).tolist()
    if not any(text.strip() for text in textList):
        st.error("The transcript column does not contain any usable text.")
        st.stop()

    st.success(str(len(dataFrame)) + " clips loaded.")
    encoder, model = loadModel()

    progressBar = st.progress(0, text="Encoding text...")
    vectors = encoder.encode(
        textList,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True
    )
    progressBar.progress(65, text="Predicting emotions...")

    with torch.no_grad():
        logits = model(torch.tensor(vectors, dtype=torch.float32)).numpy()

    predictedIds = logits.argmax(axis=1)
    outputFrame = dataFrame.copy()
    outputFrame["pred_emotion"] = [
        emotionLabels[index] for index in predictedIds
    ]
    progressBar.progress(100, text="Complete")

    st.subheader("Emotion prediction for each clip")
    st.dataframe(outputFrame[["start_s", textCol, "pred_emotion"]])

    st.download_button(
        "Download predictions CSV",
        outputFrame.to_csv(index=False).encode("utf-8"),
        "emotion_predictions.csv",
        "text/csv"
    )

    outputFrame["bin5"] = (outputFrame["start_s"] // 300).astype(int)
    trendFrame = outputFrame.groupby(
        ["bin5", "pred_emotion"]
    ).size().unstack(fill_value=0)
    trendFrame = trendFrame.div(trendFrame.sum(axis=1), axis=0)

    st.subheader("Emotion trend (5-minute bins)")
    trendFig, trendAx = plt.subplots(figsize=(10, 4))
    trendFrame.plot(ax=trendAx, marker="o")
    trendAx.set_xlabel("5-minute bin")
    trendAx.set_ylabel("Share of clips")
    st.pyplot(trendFig)

    st.subheader("Per-clip emotion timeline")
    timelineFig, timelineAx = plt.subplots(figsize=(10, 3))
    timelineAx.scatter(
        outputFrame["start_s"] / 60,
        outputFrame["pred_emotion"],
        s=18
    )
    timelineAx.set_xlabel("Minutes from episode start")
    timelineAx.set_ylabel("Predicted emotion")
    st.pyplot(timelineFig)
