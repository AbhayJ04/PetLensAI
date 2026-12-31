"""ImageNet semantic gate + optional dataset-trained binary classifier."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'models' / 'pet_classifier.keras'
# ImageNet zero-based classes: domestic cat 281–285; domestic dog breeds 151–268.
def gate(scores, minimum=.55, margin=.15):
    scores = np.asarray(scores).reshape(-1)
    if len(scores) != 1000 or not np.isfinite(scores).all():
        raise ValueError('Invalid ImageNet predictions')
    dog, cat = float(scores[151:269].sum()), float(scores[281:286].sum())
    other = max(0., 1. - dog - cat)
    values = {'Dog': dog, 'Cat': cat, 'Other': other}
    winner = max(('Dog', 'Cat'), key=values.get)
    rival = max(v for k,v in values.items() if k != winner)
    accepted = values[winner] >= minimum and values[winner] - rival >= margin
    return winner if accepted else 'Unknown', values

def decide(scores, custom=None, minimum=.55):
    label, values = gate(scores, minimum)
    if label == 'Unknown':
        return label, values, 'Insufficient evidence of a domestic cat or dog.'
    if custom is not None:
        p = float(custom)
        predicted = 'Dog' if p >= .5 else 'Cat'
        if not np.isfinite(p) or predicted != label or max(p, 1-p) < .8:
            return 'Unknown', values, 'The two models disagree or the trained model is uncertain.'
    return label, values, 'Accepted by the available model checks.'

def prepare(image):
    image = ImageOps.exif_transpose(image).convert('RGB')
    return np.asarray(image.resize((224,224), Image.Resampling.BILINEAR), dtype=np.float32)[None,...]

def load_models():
    import tensorflow as tf
    base = tf.keras.applications.MobileNetV2(weights='imagenet')
    custom = tf.keras.models.load_model(MODEL, compile=False) if MODEL.exists() else None
    return base, custom

def predict(image, base, custom=None, minimum=.55):
    x = prepare(image)
    scores = base(x / 127.5 - 1., training=False).numpy()[0]
    p = custom(x, training=False).numpy().item() if custom is not None else None
    return decide(scores, p, minimum)
