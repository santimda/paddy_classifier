---
title: Paddy Disease and Variety Classifier
emoji: "🌾"
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
short_description: Predict rice leaf disease and plant variety
python_version: "3.12"
startup_duration_timeout: 30m
---

# Paddy Classifier

Status: Kaggle training and Hugging Face deployment complete.

This project will train a multi-target image classifier for the Paddy Doctor dataset.
It will predict rice-leaf disease and plant variety, then expose the model through
a Gradio app on Hugging Face Spaces.

## Current status

- Local environment: `fastai_deploy`, Python 3.13.18
- Required fastai, PyTorch, torchvision and timm imports pass
- `convnext_small_in22k` constructs with 20 output classes
- `data/train.csv` contains 10,407 rows, 10 diseases and 10 varieties
- The full training dataset is downloaded locally under `data/`
- `fastkaggle` will be excluded from the production script
- The 200-image CPU smoke test exported a temporary model
- Smoke-test validation errors: disease `0.9500`, variety `0.7750`
- `predict.py` successfully loaded the export and returned both targets
- `smoke_test.py` passed with 400 images and 2 fine-tuning cycles in 56.7 seconds
- Smoke-test validation loss improved from `21.1506` to `3.7566`
- `kaggle_training.ipynb` is ready to clone the repository, train on Kaggle, and check inference
- The 10-cycle Kaggle model achieved 4.04% disease error and 1.30% variety error
- The downloaded Kaggle model is approximately 192.6 MB
- The live demo is available at https://huggingface.co/spaces/santimda/paddy_classifier

## Training options

Run `python train.py --help` for the full list. The important options are:

- `--data-dir`: dataset root containing `train.csv` and `train_images/`
- `--out-dir`: writable directory for `model.pkl`
- `--arch`: fastai/timm architecture, default `convnext_small_in22k`
- `--epochs`: number of fine-tuning cycles, default `5`
- `--img-size`: square transform size, default `128`
- `--subset N`: use exactly N images before splitting
- `--cpu`: force CPU training and disable half precision

The dataloader batch size is `64`, matching the original tutorial notebook's fastai
default.

Run the training-quality smoke test with:

```bash
mamba run -n fastai_deploy python smoke_test.py
```

It requires the final validation loss to be lower than the initial loss, exports the
model to `outputs/smoke_model.pkl`, and checks prediction loading.

## Kaggle Model

The full model was trained for 10 fine-tuning cycles on the complete dataset using a
GPU. Its validation errors were 4.04% for disease and 1.30% for variety. The validation
confusion matrix shows that the main disease confusion is `hispa` versus `normal`,
followed by `blast` versus `downy_mildew`. Variety errors are concentrated in
`ADT45` versus `Onthanel` and `ADT45` versus `Ponni`.

![Disease and variety confusion matrices](assets/confusion_matrices.png)

The production model is kept separately from smoke-test outputs and should be uploaded
as `model.pkl` beside `app.py` when creating the Hugging Face Space.

## Next steps

1. Create the Hugging Face Space.
2. Upload `app.py`, `predict.py`, `requirements.txt`, and the production `model.pkl`.
3. Test the deployed Space with real leaf images.
