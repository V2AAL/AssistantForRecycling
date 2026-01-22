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
Cette application utilise l'Intelligence Artificielle pour vous aider à trier vos déchets.
**Chargez une photo** (bouteille, carton, canette...) et l'IA vous dira où la jeter !
""")

# Model loading
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model('models/mon_modele_dechets.h5')
        return model
    except Exception as e:
        st.error(f"Erreur lors du chargement du modèle : {e}")
        st.error("Vérifiez que le fichier 'mon_modele_dechets.h5' est bien dans le dossier 'models'.")
        return None

model = load_model()

# Classes
LABELS = ['Carton', 'Verre', 'Métal', 'Papier', 'Plastique', 'Déchet (Autre)']

# Interface
uploaded_file = st.file_uploader("Choisissez une image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None and model is not None:
    # image display
    image = Image.open(uploaded_file)
    st.image(image, caption='Image chargée', use_column_width=True)
    
    if st.button('🔍 Analyser le déchet'):
        with st.spinner('Analyse en cours...'):
            
            img = image.resize((224, 224))
            img_array = tf.keras.preprocessing.image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            # Predict
            predictions = model.predict(img_array)
            score = tf.nn.softmax(predictions[0])
            
            class_index = np.argmax(predictions)
            resultat = LABELS[class_index]
            confiance = np.max(predictions) * 100

            st.markdown("---")
            st.success(f"### Résultat : {resultat}")
            st.info(f"Confiance de l'IA : **{confiance:.2f}%**")

            # CONSEILS DE TRI
            if resultat in ['Carton', 'Papier', 'Métal', 'Plastique']:
                st.warning("👉 **Consigne :** À jeter dans la **Poubelle JAUNE** (Recyclage).")
            elif resultat == 'Verre':
                st.warning("👉 **Consigne :** À jeter dans le **Conteneur à VERRE** (Vert).")
            else:
                st.error("👉 **Consigne :** À jeter dans la **Poubelle ORDURES MÉNAGÈRES** (Grise/Noire).")