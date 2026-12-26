"""Run a small CPU training test and require validation loss to improve."""

from __future__ import annotations

import time
from pathlib import Path

from fastai.vision.all import set_seed, vision_learner

from predict import predict_image
from train import SEED, build_dataloaders, make_losses


def main() -> None:
    set_seed(SEED, reproducible=True)
    started = time.perf_counter()
    dls = build_dataloaders(Path("data"), img_size=128, subset=400)
    disease_count = len(dls.vocab[0])
    variety_count = len(dls.vocab[1])
    combined_loss, disease_error, variety_error, disease_loss, variety_loss = make_losses(disease_count)

    learn = vision_learner(
        dls,
        "convnext_small_in22k",
        pretrained=True,
        loss_func=combined_loss,
        metrics=(disease_error, variety_error, disease_loss, variety_loss),
        n_out=disease_count + variety_count,
    )
    initial = learn.validate()
    print(f"Before training: validation loss={initial[0]:.4f}")

    learn.fine_tune(2, 0.01)
    final = learn.validate()
    print(f"After training:  validation loss={final[0]:.4f}")
    print(f"Disease error: {final[1]:.4f}")
    print(f"Variety error: {final[2]:.4f}")

    if final[0] >= initial[0]:
        raise RuntimeError("Smoke test failed: validation loss did not improve")

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "smoke_model.pkl"
    learn.export(model_path)
    image = next(Path("data/train_images").glob("*/*.jpg"))
    disease, variety = predict_image(image, model_path, top_k=3)
    print(f"Prediction check: {image.name}, disease={disease}, variety={variety}")
    print(f"Smoke test passed in {time.perf_counter() - started:.1f} seconds")


if __name__ == "__main__":
    main()
