import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="EcoTri - Classification de Déchets",
    page_icon="♻️",
    layout="centered"
)

st.title("♻️ EcoTri : Assistant de Tri Intelligent")
st.write("""
**Mode Multi-Fichiers** : Vous pouvez glisser-déposer plusieurs images en même temps.
L'IA analysera chaque déchet l'un après l'autre.
""")

# Model loading
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model('models/mon_modele_dechets.h5')
        return model
    except Exception as e:
        st.error(f"Erreur de chargement du modèle : {e}")
        return None

model = load_model()

# Classes
LABELS = ['Carton', 'Verre', 'Métal', 'Papier', 'Plastique', 'Déchet (Autre)']


def predict_image(image, model):
    img = image.resize((224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    
    predictions = model.predict(img_array)
    class_index = np.argmax(predictions)
    resultat = LABELS[class_index]
    confiance = np.max(predictions) * 100
    
    return resultat, confiance

uploaded_files = st.file_uploader(
    "Glissez vos images ici (JPG, PNG)...", 
    type=["jpg", "png", "jpeg"], 
    accept_multiple_files=True
)

if uploaded_files and model is not None:
    
    if st.button(f'🔍 Analyser les {len(uploaded_files)} images'):
        
        st.write("---") 
        progress_bar = st.progress(0)
        
        for i, uploaded_file in enumerate(uploaded_files):

            progress_bar.progress((i + 1) / len(uploaded_files))
            
            col1, col2 = st.columns([1, 2])
            
            image = Image.open(uploaded_file)
            
            with col1:
                st.image(image, caption=f"Image {i+1}", use_container_width=True)

            with col2:
                resultat, confiance = predict_image(image, model)
                
                st.subheader(f"C'est du : {resultat}")
                st.write(f"Certitude : **{confiance:.1f}%**")

                if resultat in ['Carton', 'Papier', 'Métal', 'Plastique']:
                    st.success("✅ **Poubelle JAUNE** (Recyclage)")
                elif resultat == 'Verre':
                    st.success("✅ **Conteneur à VERRE** (Vert)")
                else:
                    st.error("🗑️ **Poubelle ORDURES MÉNAGÈRES** (Noire)")

            st.divider()
        
        st.success("Analyse terminée !")