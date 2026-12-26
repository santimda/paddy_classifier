"""Predict disease and variety from one rice leaf image."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from fastai.learner import load_learner


def predict_image(image_path: str | Path, model_path: str | Path = "model.pkl", top_k: int = 5):
    learner = load_learner(model_path, cpu=True)
    test_dl = learner.dls.test_dl([Path(image_path)])
    inputs = test_dl.one_batch()[0]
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
