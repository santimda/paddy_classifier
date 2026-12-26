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
- Smoke-test validation errors: disease `0.6000`, variety `0.5500`
- `predict.py` successfully loaded the export and returned both targets

## Next steps

1. Train the first full model on Kaggle with a GPU.
2. Record the disease and variety validation errors.
3. Add a separate Kaggle runner notebook that imports the scripts.
4. Deploy the model with Gradio on Hugging Face Spaces.
