# AGENT.md: Paddy disease and variety classifier

## Goal

Build a small, working image classifier for the Kaggle **Paddy Doctor** dataset
(`paddy-disease-classification`) that predicts, for a rice leaf photo:

1. the **disease** (10 classes, including `normal`), and
2. the **plant variety** (the dataset's `variety` column).

The end result is a trained model deployed as a Gradio demo on Hugging Face Spaces.
This is a learning and portfolio project. A clean, working, easy-to-read repo matters
more than a high leaderboard score.

## Starting point

- The repo contains a copy of the original tutorial notebook (Jeremy Howard's
  "Road to the Top" series for this competition, written a few years ago).
  Read it first. It is the reference for the method, not for package versions.
- The tutorial predates current library versions, so expect breakage in fastai, timm,
  PyTorch, pandas and Kaggle helper code (`fastkaggle`/`setup_comp`).
  Fix what breaks with the smallest change. Do not rewrite the approach.
- The multi-target part of the tutorial (disease plus variety from one model) is the
  relevant design. The labels come from `train.csv` (columns such as `image_id`,
  `label`, `variety`, `age`) and the images are in `train_images/<disease>/`.
  Locally, the data is in `./data`, with `train.csv`, but no images have been 
  downloaded yet as the whole dataset is too large. 

## Environment and constraints

- Local machine: **no GPU**. Local runs are only smoke tests (tiny subset, 1 epoch,
  small images, CPU). Real training happens on **Kaggle** with a GPU.
- Python environment to use locally: the existing mamba environment named **`fastai_deploy`**.
  Do not create a new environment without asking.
- Keep it simple. No Docker, no CI, no experiment trackers, no config frameworks, no
  package structure beyond what is listed below.

## Step 1: Check dependencies (do this first, change nothing yet)

In `fastai_deploy`, report:
- Python version, and installed versions of `torch`, `torchvision`, `fastai`, `fastcore`,
  `timm`, `pandas`, `numpy`, `Pillow`, `scikit-learn`, `gradio`, `huggingface_hub`.
- What the notebook imports and calls, and which of those are missing or incompatible
  with the installed versions.
- Whether Kaggle's current default image already has what is needed (so the Kaggle run
  may need no extra installs).

Output a short table: package, installed, needed, action. **Do not install or upgrade
anything until I approve the list.** This approval has now been given for the project
environment, including `timm`.

### Dependency audit result

The `fastai_deploy` environment is the project environment. It has working imports for
PyTorch, torchvision, fastai, fastcore, pandas, numpy, Pillow, scikit-learn, Gradio and
`huggingface_hub`. `timm` was installed and the tutorial architecture
`convnext_small_in22k` constructs successfully with 20 output classes. `fastkaggle` is
excluded from the project script; its Kaggle setup and notebook-push helpers will be
replaced by explicit paths and command-line arguments.

The local smoke check reported: Python 3.13.18, torch 2.15.0+cu132, torchvision 0.29.2+cu132,
fastai 2.8.12, fastcore 2.2.44 and timm 1.0.32. CUDA is not available on the local machine,
so local training remains CPU-only. `pip check` reported no broken requirements.

### Project Status

The scripts are in place: `train.py`, `predict.py`, `app.py`, `smoke_test.py` and
`requirements.txt`. The original tutorial notebook and checkpoint remain untouched. The
downloaded data is in the standard layout under `data/` and is ignored by git.

The initial 200-image smoke test completed in `fastai_deploy` with
`python train.py --subset 200 --epochs 1 --cpu`. It reported a
disease validation error of 0.9500 and a variety validation error of 0.7750, and
`predict.py` loaded the export and returned predictions for both targets. These metrics are
only pipeline checks from a tiny subset and one epoch, not model-quality results.

The training dataloader uses batch size 64, matching the original notebook's fastai default.
The script documents every command-line flag in `train.py --help`. The Kaggle runner clones
or pulls the repository, runs the script on the attached dataset and GPU, exports
`/kaggle/working/model.pkl`, and performs a prediction check.

`smoke_test.py` also runs a deterministic 400-image CPU check with two fine-tuning cycles.
It requires the final validation loss to improve, then verifies export and prediction loading.
The current run passed in 56.7 seconds: validation loss improved from 21.1506 to 3.7566,
with final disease error 0.4000 and variety error 0.4750.

The smoke test exports `outputs/smoke_model.pkl` so it cannot overwrite a full trained
model at `outputs/model.pkl`.

`kaggle_training.ipynb` is the separate Kaggle runner. It clones or pulls
`https://github.com/santimda/paddy_classifier`, checks the attached dataset and GPU, runs
the full ten-cycle training command, verifies `/kaggle/working/model.pkl`, and runs a
post-training prediction check.

The completed 10-cycle Kaggle run reported disease error 0.0404 and variety error 0.0130.
For validation analysis after loading the exported learner, the notebook rebuilds the
validation dataloaders and adds `Normalize.from_stats(*imagenet_stats)` after the batch
transforms. This is needed for the reconstructed dataloaders; the training learner's
normalization is applied automatically by `vision_learner`.

The Hugging Face Space at `santimda/paddy_classifier` is running on ZeroGPU. Its app loads
the trusted exported learner with a Python 3.13-to-3.12 pathlib pickle compatibility shim,
then performs CPU inference with direct PIL/torchvision preprocessing. Ten random local
validation images were checked after this refactor: disease and variety top-1 were both
10/10. The live Space API returned both prediction outputs successfully.

The Space includes nine disease-labeled example images selected randomly from Google Images.
Their predictions are illustrative because those images are outside the training distribution.

## Step 2: Make a plan

Propose a plan before writing code, covering:
- The minimal repo layout (suggested below), and what is removed from the notebook.
- How the notebook becomes a script (see step 3).
- Which tutorial code is likely to be broken by version changes, and your intended fix.
- How the Kaggle run works (push the script, run, download `model.pkl`).
- How to download a small batch of images for smoke tests locally. 

Wait for my approval of the plan.

## Step 3: Convert the notebook to a script

Suggested layout:

```
paddy/
  AGENT.md
  README.md          # a few lines: what it is, how to run locally, how to train on Kaggle
  train.py           # data -> model -> train -> evaluate -> export
  predict.py         # load model.pkl, predict on one image (also used by the app)
  app.py             # Gradio app for Hugging Face
  requirements.txt   # for local smoke tests and the Space
```

`train.py` requirements:
- Command-line flags, kept minimal: `--data-dir`, `--out-dir`, `--arch`, `--epochs`,
  `--img-size`, `--subset N` (use only N images for the smoke test), `--cpu`.
- The defaults must run on Kaggle (paths under `/kaggle/input` and `/kaggle/working`).
- Print the validation error rate for both targets at the end.
- Export the model to the output directory (never to the input directory).

## Step 4: Smoke test locally

Run `train.py --subset 200 --epochs 1 --cpu` with small images. The goal is only to
confirm that the pipeline runs end to end, the exported file loads, and `predict.py`
returns a disease and a variety for one image. Do not tune anything locally.

## Step 5: Train on Kaggle

Give me exact instructions for running the script there (upload or git clone, the
dataset attached, GPU on). Report the final errors for disease and variety. A first
model with the settings from the notebook is enough. Do not start hyperparameter
searches.

## Step 6: Upload to Hugging Face

- Create a Gradio Space using `app.py`, `requirements.txt` and `model.pkl` (about
  200 MB for ConvNeXt-small; the file needs git LFS or the web uploader).
- The app shows the top predictions with probabilities for both disease and variety.
- Test the deployed Space with a few real leaf images.

## Pitfalls already found in this project (avoid repeating them)

1. **`resize_images` flattened the class folders** in my environment, so every image was
   labelled with the destination folder name and the loss was flat. If images are
   resized, resize with a plain loop that preserves the relative folder structure
   (`PIL` `thumbnail`), or avoid pre-resizing locally. Always print `dls.vocab` and
   the per-class counts before training.
2. **`learn.export` on a read-only path** (the Kaggle input folder) crashes after it has
   emptied `learn.dls`. Always export to `/kaggle/working/...` (or a local output
   folder), and never keep using a learner after a failed export.
3. **Normalisation.** `vision_learner` adds the pretrained model's `Normalize`
   transform to the dataloaders. If dataloaders are rebuilt by hand, add it back, or the
   model predicts mostly one class. After any change, check that `learn.validate()`
   reproduces the expected error before exporting.
4. **Leftover state in notebooks** caused misleading results once. The script avoids this
   by running from a clean process.
5. Item transforms: `Resize((H, W), method=ResizeMethod.Pad, pad_mode=PadMode.Zeros)`
   with aspect-ratio-preserving batch sizes worked well (images are mostly 4:3
   portrait, 480x640). Random-crop `Resize` also works, but loses part of the leaf.

## Working rules for the agent

- Ask before installing packages, creating environments, or deleting files.
- Prefer small diffs. Keep the notebook's logic and naming where possible.
- If something in the tutorial no longer works, say what changed (check the current
  library docs) and apply the smallest fix. Do not guess at version history.
- Never commit data, model files or credentials. Add `*.pkl`, `data/`, and `.env`
  to `.gitignore`. Hugging Face and Kaggle tokens come from environment variables.
- After each step, summarise in a few lines what changed and what is next.

## Definition of done

- `python train.py --subset 200 --epochs 1 --cpu` runs locally in `fastai_deploy`.
- The Kaggle run produces `model.pkl` with a disease error rate of about 5-10% and a
  reported variety error rate.
- `predict.py` and the Hugging Face Space return disease and variety for a test image.
- `README.md` explains the training setup, results, smoke test, Kaggle workflow, and deployed demo.
