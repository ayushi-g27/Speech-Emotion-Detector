from __future__ import annotations

import gradio as gr
from gradio_client import utils as gradio_client_utils

from src.baseline_inference import predict_baseline_emotion


_original_json_schema_to_python_type = gradio_client_utils.json_schema_to_python_type


def _safe_json_schema_to_python_type(schema):
    try:
        return _original_json_schema_to_python_type(schema)
    except TypeError:
        return "Any"


gradio_client_utils.json_schema_to_python_type = _safe_json_schema_to_python_type


def classify_audio(audio_file: str | None) -> str:
    if not audio_file:
        return "No audio provided."

    predicted_label, scores = predict_baseline_emotion(audio_file)

    lines = [f"Predicted emotion: {predicted_label}", "", "Class probabilities:"]
    for row in scores.itertuples(index=False):
        lines.append(f"- {row.emotion}: {row.score:.4f}")

    return "\n".join(lines)


demo = gr.Interface(
    fn=classify_audio,
    inputs=gr.Audio(sources=["upload", "microphone"], type="filepath", label="Upload or record audio"),
    outputs=gr.Textbox(label="Prediction", lines=10),
    title="Speech Emotion Detection",
    description=(
        "Portfolio prototype for a SymSys-style project connecting AI, "
        "cognitive science, and mental health."
    ),
    allow_flagging="never",
)


if __name__ == "__main__":
    demo.launch(share=True, show_api=False)
