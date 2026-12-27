"""Gradio demo for the Paddy Doctor multi-target classifier."""

from pathlib import Path

try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr

from predict import load_model, predict_with_learner


MODEL_PATH = Path(__file__).with_name("model.pkl")
ASSETS_DIR = Path(__file__).with_name("assets")
EXAMPLES = [
    [str(ASSETS_DIR / "bacterial_leaf_blight.png")],
    [str(ASSETS_DIR / "bacterial_leaf_streak.png")],
    [str(ASSETS_DIR / "bacterial_panicle_blight.jpg")],
    [str(ASSETS_DIR / "blast.jpg")],
    [str(ASSETS_DIR / "brown_spot.png")],
    [str(ASSETS_DIR / "dead_heart.png")],
    [str(ASSETS_DIR / "hispa.png")],
    [str(ASSETS_DIR / "normal.jpeg")],
    [str(ASSETS_DIR / "tungro.png")],
]

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Could not find the model at {MODEL_PATH}")

print(f"Loading model from {MODEL_PATH}...")
learn = load_model(MODEL_PATH)
print(f"Disease classes: {list(learn.dls.vocab[0])}")
print(f"Variety classes: {list(learn.dls.vocab[1])}")

if spaces is not None:

    @spaces.GPU(duration=1)
    def _zero_gpu_compatibility():
        """Keep the app compatible with free ZeroGPU Space hosting."""
        return None


def classify_image(image):
    """Predict rice-leaf disease and plant variety from an uploaded image."""
    if image is None:
        return {}, {}
    return predict_with_learner(learn, image, top_k=5)


CSS = """
#app-container { max-width: 1050px; margin: 0 auto; }
.dark .gradio-container { color: var(--body-text-color); }
"""

with gr.Blocks(title="Paddy Disease and Variety Classifier") as demo:
    gr.Markdown(
        """
        # Paddy Disease and Variety Classifier

        Upload a rice leaf image to predict its **disease** and **plant variety**.
        The example images have known disease labels, but their varieties are unknown.
        The examples were selected randomly from Google Images rather than the training
        dataset, so their predictions can differ from their reference labels.
        """
    )

    with gr.Row(elem_id="app-container"):
        with gr.Column():
            image = gr.Image(
                type="filepath",
                label="Rice leaf image",
                sources=["upload", "webcam"],
            )
            classify = gr.Button("Classify image", variant="primary")
        with gr.Column():
            disease_predictions = gr.Label(num_top_classes=5, label="Disease")
            variety_predictions = gr.Label(num_top_classes=5, label="Variety")

    classify.click(
        classify_image,
        inputs=image,
        outputs=[disease_predictions, variety_predictions],
        api_name="classify",
    )
    image.change(
        classify_image,
        inputs=image,
        outputs=[disease_predictions, variety_predictions],
        api_name="classify_on_upload",
    )

    gr.Examples(
        EXAMPLES,
        inputs=image,
        outputs=[disease_predictions, variety_predictions],
        fn=classify_image,
        cache_examples=False,
    )

    gr.Markdown(
        "Model predictions are for educational use and are not a substitute for expert diagnosis."
    )


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Citrus(), css=CSS, mcp_server=True)
