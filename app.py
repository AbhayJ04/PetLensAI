import io
import streamlit as st
from PIL import Image, UnidentifiedImageError
from inference import load_models, predict

st.set_page_config(page_title='PetLens AI', page_icon='🐾', layout='wide')
st.caption('PETLENS / COMPUTER VISION LAB')
st.title('Meet your image classifier.')
st.write('Identify domestic cats and dogs, with an uncertainty-aware rejection check for unsupported images.')
@st.cache_resource
def models():
    return load_models()
with st.sidebar:
    st.header('Analysis settings')
    threshold = st.slider('Minimum pet evidence', .55, .95, .55, .05)
    st.caption('Higher values reject more images. Scores are not calibrated probabilities.')
    st.markdown('**Architecture** · MobileNetV2 / ImageNet\n\n**Input** · 224 × 224 RGB\n\n**Output** · Cat, Dog or Unknown')
file = st.file_uploader('Upload a JPG, PNG or WEBP image', type=['jpg','jpeg','png','webp'])
if file is not None:
    try:
        if file.size > 10*1024*1024: raise ValueError('Maximum image size is 10 MB.')
        with Image.open(io.BytesIO(file.getvalue())) as raw:
            if raw.width * raw.height > 20_000_000: raise ValueError('Image exceeds 20 megapixels.')
            raw.load()
            from PIL import ImageOps
            image = ImageOps.exif_transpose(raw).convert('RGB')
    except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as e:
        st.error(f'Invalid image: {e}'); st.stop()
    a,b = st.columns(2)
    with a: st.image(image, caption='Uploaded image', use_container_width=True)
    with b:
        try:
            with st.spinner('Loading model and analysing image…'):
                base, custom = models()
                label, scores, reason = predict(image, base, custom, threshold)
        except Exception as e:
            st.error('Model unavailable. Check deployment logs and internet access.'); st.caption(type(e).__name__); st.stop()
        st.caption('Dataset-trained + ImageNet gate' if custom is not None else 'Pretrained ImageNet demo (custom model not installed)')
        if label == 'Unknown': st.warning('Unsupported or uncertain image. Upload a clear photo of one domestic cat or dog.')
        else: st.success(f'Prediction: {label}')
        st.write(reason)
        for name, value in scores.items():
            st.write(f'{name} evidence: {value:.1%}')
            st.progress(min(1., max(0., value)))
else:
    st.info('Upload an image to start. Try a cat, a dog, and a non-pet image to compare outcomes.')
st.divider()
st.caption('Research prototype · Not a veterinary tool · Rejection is heuristic and may fail on unfamiliar or mixed images.')
