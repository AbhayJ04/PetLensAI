# PetLens AI

An uncertainty-aware computer vision application for domestic cat and dog classification using MobileNetV2 transfer learning and semantic rejection. The Streamlit interface accepts user images and returns Cat, Dog, or Unknown rather than forcing every input into a binary category.

## Architecture

```mermaid
flowchart TD
 A[Image upload] --> B[Validation and RGB resize]
 B --> C[ImageNet MobileNetV2]
 C --> D{Pet evidence and margin pass?}
 D -->|No| E[Unknown]
 D -->|Yes| F{Custom classifier available?}
 F -->|No| G[Pretrained prediction]
 F -->|Yes| H{Confident agreement?}
 H -->|Yes| I[Cat or Dog]
 H -->|No| E
```

## Dataset and methodology

The [Cats vs Dogs dataset](https://www.tensorflow.org/datasets/catalog/cats_vs_dogs) contains 23,262 labeled images in TFDS version 4.0.1. The training pipeline uses disjoint 80/10/10 splits, train-only augmentation, ImageNet initialization, a frozen feature extractor followed by fine-tuning, and validation-loss-based model selection. Test metrics include precision, recall, F1, accuracy, ROC-AUC and a confusion matrix. No measured training results are included until the pipeline is executed.

The rejection gate aggregates ImageNet domestic dog and cat class scores and rejects inputs with inadequate evidence or insufficient separation from competing groups. A trained binary classifier, when available, must also agree with the gate and meet its own confidence threshold. This is a heuristic, not a guaranteed out-of-distribution detector; neither model is calibrated, and mixed images or unfamiliar inputs may be misclassified.

## Quick start

Python 3.11 recommended. No API key required. Internet access is required for the initial ImageNet weights download and dataset acquisition.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The application works in clearly labeled pretrained-demo mode without a custom checkpoint.

## Training

Use a separate environment or Google Colab with a GPU:

```bash
python -m pip install -r requirements-train.txt
python train.py --epochs 5 --fine-epochs 3
```

The training notebook in this repository provides a Colab workflow. The script writes `models/pet_classifier.keras`, `reports/metrics.json`, `reports/confusion_matrix.png` and `reports/learning_curves.png`. Commit the checkpoint and reports after training to enable the combined model in deployment. If a checkpoint exceeds GitHub's 100 MiB file limit, use a supported artifact hosting strategy instead; the application expects the checkpoint at the indicated local path.

## Deployment

Deploy `app.py` from a GitHub repository using [Streamlit Community Cloud](https://share.streamlit.io/). Select Python 3.11 in advanced settings. The root `requirements.txt` installs CPU inference dependencies only. Set the app visibility to public to share its generated URL.

## Validation

```bash
python -m unittest discover -s tests -v
```

Unit tests cover synthetic gate outputs, model disagreement and image preprocessing. For meaningful rejection evaluation, use an independent labeled collection of non-pet animals, objects, people, and ambiguous images. Report rejection rate and false acceptance rate separately from binary test accuracy. See `evaluate_rejection.py`.

## Limitations and responsible use

This is single-image classification, not bounding-box detection, breed identification or veterinary diagnosis. The binary dataset does not include a negative class; the separate ImageNet gate supplies a rejection heuristic. Thresholds are initial design choices, not validated operating points. Uploaded files are processed in memory by the application; deployment infrastructure has its own privacy terms. Do not upload sensitive images.

## References

- [Cats vs Dogs — TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/cats_vs_dogs)
- [MobileNetV2 paper](https://arxiv.org/abs/1801.04381)
- [Keras MobileNet models](https://keras.io/api/applications/mobilenet/)
- [Streamlit deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

Project source is provided under the MIT license; dataset and pretrained weights retain their respective terms.
