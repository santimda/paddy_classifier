"""Predict disease and variety from one rice leaf image."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor


class _CompatUnpickler(pickle.Unpickler):
    """Load pathlib objects pickled by Python 3.13 in Python 3.12."""

    def find_class(self, module, name):
        if module == "pathlib._local":
            module = "pathlib"
        return super().find_class(module, name)


class _CompatPickle:
    Unpickler = _CompatUnpickler


def load_model(model_path: str | Path = "model.pkl"):
    """Load a learner for CPU inference."""
    # The exported learner is trusted and direct loading avoids fastai's loader
    # masking import errors in the Space runtime.
    learner = torch.load(
        model_path,
        map_location="cpu",
        pickle_module=_CompatPickle,
        weights_only=False,
    )
    device = torch.device("cpu")
    learner.dls.cpu()
    learner.model.to(device)
    learner.dls.device = device
    learner.model.eval()
    return learner


def predict_with_learner(learner, image_path: str | Path, top_k: int = 5):
    """Return top disease and variety probabilities using a loaded learner."""
    transform = Compose(
        [
            Resize(128, antialias=True),
            CenterCrop(128),
            ToTensor(),
            Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    image = Image.open(image_path).convert("RGB")
    inputs = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = learner.model(inputs)
    disease_count = len(learner.dls.vocab[0])
    disease_probs = outputs[:, :disease_count].softmax(dim=1)[0]
    variety_probs = outputs[:, disease_count:].softmax(dim=1)[0]

    def top_predictions(probabilities, vocab):
        values, indices = probabilities.topk(min(top_k, len(vocab)))
        return {str(vocab[index]): float(value) for value, index in zip(values, indices)}

    return (
        top_predictions(disease_probs, learner.dls.vocab[0]),
        top_predictions(variety_probs, learner.dls.vocab[1]),
    )


def predict_image(image_path: str | Path, model_path: str | Path = "model.pkl", top_k: int = 5):
    """Load a model and predict one image; convenient for the command line."""
    return predict_with_learner(load_model(model_path), image_path, top_k)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("model.pkl"))
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    disease, variety = predict_image(args.image, args.model, args.top_k)
    print("Disease:", disease)
    print("Variety:", variety)


if __name__ == "__main__":
    main()
