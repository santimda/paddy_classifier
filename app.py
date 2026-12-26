"""Gradio demo for the Paddy Doctor multi-target classifier."""

from pathlib import Path

import gradio as gr

from predict import predict_image


MODEL_PATH = Path(__file__).with_name("model.pkl")


def predict(image):
    if image is None:
        return {}, {}
    disease, variety = predict_image(image, MODEL_PATH)
    return disease, variety


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="filepath", label="Rice leaf image"),
    outputs=[
        gr.Label(num_top_classes=5, label="Disease"),
        gr.Label(num_top_classes=5, label="Variety"),
    ],
    title="Paddy Disease and Variety Classifier",
    description="Predicts the disease and plant variety from a rice leaf image.",
)


if __name__ == "__main__":
    demo.launch()
