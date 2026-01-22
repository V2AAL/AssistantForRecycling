import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# --- CONFIGURATION ---
st.set_page_config(page_title="EcoTri - Comparateur Multi", page_icon="♻️", layout="centered")

st.title("♻️ EcoTri : Comparaison de Modèles")
st.write("Comparez l'efficacité entre un modèle simple et un modèle expert sur **plusieurs images** à la fois.")

# --- SIDEBAR (Choix du modèle) ---
st.sidebar.title("Configuration")
model_choice = st.sidebar.radio(
    "Choisissez le cerveau de l'IA :",
    ("Modèle Simple (Rapide, Figé)", "Modèle Expert (Fine-Tuned)")
)

# --- CHARGEMENT DU MODÈLE DYNAMIQUE ---
@st.cache_resource
def load_selected_model(choice):
    try:
        # Assure-toi que les noms correspondent bien à tes fichiers
        if choice == "Modèle Simple (Rapide, Figé)":
            return tf.keras.models.load_model('models/mobilenet_frozen.h5')
        else:
            return tf.keras.models.load_model('models/mobilenet_finetuned.h5')
    except Exception as e:
        st.error(f"Erreur : Impossible de charger le fichier .h5. Vérifiez le dossier 'models'. \nDetail: {e}")
        return None

# Chargement du modèle choisi
model = load_selected_model(model_choice)

# Affichage info modèle
if model:
    if "Simple" in model_choice:
        st.info("ℹ️ **Modèle Simple** : Formes générales uniquement. (Tendance à confondre Verre/Plastique)")
    else:
        st.success("🚀 **Modèle Expert** : Ré-entraîné sur les textures spécifiques des déchets.")

# --- CLASSES ---
LABELS = ['Carton', 'Verre', 'Métal', 'Papier', 'Plastique', 'Déchet (Autre)']

# --- FONCTION PRÉDICTION ---
def predict(image, model):
    # Prétraitement
    img = image.resize((224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    
    # Prédiction
    predictions = model.predict(img_array)
    class_index = np.argmax(predictions)
    confidence = np.max(predictions) * 100
    
    return LABELS[class_index], confidence, predictions[0]

# --- INTERFACE (MULTI-UPLOAD) ---
# accept_multiple_files=True est réactivé
uploaded_files = st.file_uploader(
    "Glissez vos images ici (JPG, PNG)...", 
    type=["jpg", "png", "jpeg"], 
    accept_multiple_files=True
)

if uploaded_files and model:
    
    # Bouton pour tout lancer
    if st.button(f"Lancer l'analyse sur {len(uploaded_files)} images"):
        
        st.write("---")
        progress_bar = st.progress(0)
        
        # BOUCLE SUR CHAQUE IMAGE
        for i, uploaded_file in enumerate(uploaded_files):
            # Mise à jour barre de progression
            progress_bar.progress((i + 1) / len(uploaded_files))
            
            # Mise en page : Image à gauche | Résultats à droite
            col1, col2 = st.columns([1, 2])
            
            image = Image.open(uploaded_file)
            
            # --- COLONNE 1 : IMAGE ---
            with col1:
                st.image(image, caption=f"Image {i+1}", use_container_width=True)

            # --- COLONNE 2 : ANALYSE ---
            with col2:
                # Prédiction
                res, conf, probs = predict(image, model)
                
                # Affichage résultat
                st.subheader(f"C'est du : {res}")
                st.metric(label="Confiance", value=f"{conf:.1f}%")
                
                # Petit graphique des probabilités (Pour la comparaison)
                with st.expander("Voir les détails (Probabilités)"):
                    st.bar_chart(probs)
                
                # Commentaire intelligent pour la démo
                if res == 'Verre' and "Simple" in model_choice:
                    st.warning("⚠️ Le modèle simple a souvent du mal avec la transparence du verre.")
                
                # Consignes de tri
                if res in ['Carton', 'Papier', 'Métal', 'Plastique']:
                    st.success("✅ Poubelle JAUNE (Recyclage)")
                elif res == 'Verre':
                    st.success("✅ Conteneur à VERRE")
                else:
                    st.error("🗑️ Poubelle NOIRE")
            
            st.divider() # Ligne de séparation entre les images
        
        st.success("Analyse terminée !")