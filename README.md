# Paddy Classifier

Status: script conversion and local smoke test complete; Kaggle training not started.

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
- The 200-image CPU smoke test exported `outputs/model.pkl`
- Smoke-test validation errors: disease `0.9500`, variety `0.7750`
- `predict.py` successfully loaded the export and returned both targets
- `smoke_test.py` passed with 400 images and 2 fine-tuning cycles in 56.7 seconds
- Smoke-test validation loss improved from `21.1506` to `3.7566`
- `kaggle_training.ipynb` is ready to clone the repository, train on Kaggle, and check inference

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
model, and checks prediction loading.

## Next steps

1. Train the first full model on Kaggle with a GPU.
2. Record the disease and variety validation errors.
3. Download the resulting `model.pkl`.
4. Deploy the model with Gradio on Hugging Face Spaces.
