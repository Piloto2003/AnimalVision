"""AnimalVision public web application: upload/camera -> inference -> probabilities."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras
from image_utils import load_image, image_array, IMAGE_SIZE

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='AnimalVision',page_icon='🐾',layout='centered')

@st.cache_resource
def load_classifier():
    metadata=json.loads((ROOT/'models'/'class_names.json').read_text(encoding='utf-8'))
    model=keras.models.load_model(ROOT/'models'/'animalvision.keras',compile=False)
    if metadata['image_size']!=list(IMAGE_SIZE) or model.output_shape[-1]!=len(metadata['class_names']):
        raise ValueError('Model and preprocessing metadata do not match.')
    return model,metadata

st.title('🐾 AnimalVision')
st.caption('Intelligent animal image classification · Transfer Learning · Phase III')
try:
    model,metadata=load_classifier()
except Exception as exc:
    st.error(f'Cannot load the trained model: {exc}')
    st.stop()
names=metadata['class_names']
st.write('Supported classes: '+', '.join(names))
mode=st.radio('Image source',['Upload a file','Use camera'],horizontal=True)
source=(st.file_uploader('Choose an animal image',type=['jpg','jpeg','png','webp'])
        if mode=='Upload a file' else st.camera_input('Capture an animal image'))
if source is not None:
    try:
        image=load_image(source)
        st.image(image,caption='Submitted image',width=400)
        array=image_array(image)[None,...]
        start=perf_counter()
        probabilities=model(array,training=False).numpy()[0]
        elapsed=(perf_counter()-start)*1000
        best=int(np.argmax(probabilities))
        st.subheader(f'Prediction: {names[best]}')
        st.metric('Model confidence',f'{probabilities[best]:.2%}')
        scores=pd.DataFrame({'Class':names,'Probability':probabilities}).sort_values('Probability',ascending=False)
        for row in scores.itertuples(index=False):
            st.write(f'{row.Class}: {row.Probability:.2%}')
            st.progress(float(np.clip(row.Probability,0,1)))
        st.caption(f'Model inference: {elapsed:.1f} ms (excluding image upload).')
        st.info('The model always selects one supported class. Confidence is not a guarantee of correctness, especially for unknown animals or unrelated images.')
    except Exception as exc:
        st.error(f'Unable to classify this image: {exc}')
