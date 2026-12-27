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

# Paddy Disease and Variety Classifier

Upload a rice leaf image to predict its disease and plant variety.

The model was trained on the Paddy Doctor dataset with a multi-target fastai
classifier. The example images are disease-labeled images selected randomly from
Google Images, not from the training dataset, so their predictions are illustrative.

The model achieved validation errors of 4.04% for disease and 1.30% for variety on
the final Kaggle run.
