# Paddy Classifier

This project is a multi-target image classifier for the Kaggle Paddy Doctor
dataset. Given a rice leaf image, it predicts both the leaf disease and the
plant variety. The model uses fastai and a pretrained ConvNeXt-small backbone.

## Results

The final model was trained on the complete training set with a GPU for 10
fine-tuning cycles. On the fixed 20% validation split it achieved:

- Disease error: **4.04%**
- Variety error: **1.30%**
- Model size: approximately **192.6 MB**

![Disease and variety confusion matrices](assets/confusion_matrices.png)

The main disease confusions were `hispa` versus `normal` and `blast` versus
`downy_mildew`. Variety errors were concentrated in `ADT45` versus `Onthanel`
and `ADT45` versus `Ponni`.

## Demo

Try the deployed Gradio app on Hugging Face Spaces:

<https://huggingface.co/spaces/santimda/paddy_classifier>

The production `model.pkl` is uploaded to the Space and is intentionally not
stored in this GitHub repository. The demo also includes disease-labeled
examples selected randomly from Google Images; they are illustrative and may
not match the model's training distribution.

## Local Smoke Test

Use the existing `fastai_deploy` environment and the downloaded dataset:

```bash
mamba run -n fastai_deploy python smoke_test.py
```

The smoke test trains on 400 images for two fine-tuning cycles, requires the
validation loss to improve, exports `outputs/smoke_model.pkl`, and checks
prediction loading. It normally completes in under one minute on the local CPU.

## Kaggle Training

Attach the Paddy Doctor dataset to a GPU Kaggle notebook and run
`kaggle_training.ipynb`. The notebook clones or pulls the GitHub repository,
runs the full training script, writes `/kaggle/working/model.pkl`, and checks
inference on a real leaf image.

## Repository

- `train.py`: data loading, training, validation, and model export
- `predict.py`: reusable and command-line inference
- `app.py`: Gradio Space application
- `kaggle_training.ipynb`: Kaggle GPU runner
