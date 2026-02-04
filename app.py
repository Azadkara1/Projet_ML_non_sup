import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.cluster import KMeans, MiniBatchKMeans, DBSCAN
from sklearn.decomposition import PCA
import time
import io

# --- 1. CONFIGURATION DE LA PAGE ---
st.set_page_config(page_title="Projet Segmentation YNOV", page_icon="🖼️", layout="wide")

st.title("🖼️ Segmentation d'Images - Projet IA")
st.markdown("""
**Projet de Machine Learning Non-Supervisé.**
Chargez une image pour la segmenter par couleurs.
""")

# --- 2. CLASSES DES MODÈLES (Back-end) ---
class ImageSegmenter:
    def __init__(self, n_clusters, use_pca=False):
        self.n_clusters = n_clusters
        self.use_pca = use_pca
        self.model = None
        self.centers = None
        self.labels = None
        self.pca_model = None
        self.n_clusters_found = n_clusters

    def fit(self, X):
        # Prétraitement ACP
        data_to_fit = X
        if self.use_pca:
            # On réduit à 3 dimensions pour garder l'info couleur principale
            self.pca_model = PCA(n_components=3)
            data_to_fit = self.pca_model.fit_transform(X)
        
        # Entraînement spécifique
        self._fit_model(data_to_fit)

        # Post-traitement : Si ACP, on inverse pour retrouver les vraies couleurs RGB
        if self.use_pca and self.centers is not None:
             self.centers = self.pca_model.inverse_transform(self.centers)

    def _fit_model(self, X):
        raise NotImplementedError()

    def reconstruct_image(self, original_shape):
        if self.centers is None or self.labels is None:
            return None
        segmented_flat = self.centers[self.labels]
        img_reconstructed = segmented_flat.reshape(original_shape[0], original_shape[1], 3)
        return np.clip(img_reconstructed, 0, 1)

class SegmentationKMeans(ImageSegmenter):
    def _fit_model(self, X):
        self.model = KMeans(n_clusters=self.n_clusters, n_init=3, random_state=42)
        self.labels = self.model.fit_predict(X)
        self.centers = self.model.cluster_centers_

class SegmentationMiniBatch(ImageSegmenter):
    def _fit_model(self, X):
        self.model = MiniBatchKMeans(n_clusters=self.n_clusters, n_init=3, batch_size=2048, random_state=42)
        self.labels = self.model.fit_predict(X)
        self.centers = self.model.cluster_centers_

class SegmentationDBSCAN(ImageSegmenter):
    def __init__(self, n_clusters, use_pca=False, eps=0.05):
        super().__init__(n_clusters, use_pca)
        self.eps = eps 

    def _fit_model(self, X):
        # DBSCAN est lourd, on échantillonne si l'image est géante
        if len(X) > 20000: # Limite de sécurité pour la RAM
             pass 
             
        self.model = DBSCAN(eps=self.eps, min_samples=50, n_jobs=-1)
        self.labels = self.model.fit_predict(X)

        # Calcul des centres et du nombre de clusters
        unique_labels = set(self.labels)
        self.n_clusters_found = len(unique_labels) - (1 if -1 in unique_labels else 0)
        
        self.centers = np.zeros((len(unique_labels), 3))
        for label in unique_labels:
            if label == -1:
                self.centers[-1] = [0, 0, 0] # Bruit = Noir
            else:
                self.centers[label] = X[self.labels == label].mean(axis=0)

# --- 3. FONCTIONS UTILITAIRES ---
@st.cache_data
def load_image(image_file, resize_width=300):
    img = Image.open(image_file)
    w_percent = (resize_width / float(img.size[0]))
    h_size = int((float(img.size[1]) * float(w_percent)))
    img = img.resize((resize_width, h_size))
    img_array = np.array(img) / 255.0
    if img_array.shape[2] > 3: img_array = img_array[:, :, :3]
    h, w, c = img_array.shape
    return img_array.reshape(-1, 3), (h, w), img

def plot_3d_clusters(X, labels, title="Distribution 3D des pixels"):
    """Affiche un scatter plot 3D des pixels colorés par leur cluster"""
    # On échantillonne 1000 points max pour la fluidité du graphique
    if len(X) > 1000:
        idx = np.random.choice(len(X), 1000, replace=False)
        X_sample = X[idx]
        labels_sample = labels[idx]
    else:
        X_sample = X
        labels_sample = labels

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X_sample[:, 0], X_sample[:, 1], X_sample[:, 2], c=labels_sample, cmap='viridis', s=10)
    ax.set_xlabel('Rouge / Axe 1')
    ax.set_ylabel('Vert / Axe 2')
    ax.set_zlabel('Bleu / Axe 3')
    ax.set_title(title)
    return fig

# --- 4. INTERFACE LATÉRALE (SIDEBAR) ---
st.sidebar.header("1. Données")
uploaded_file = st.sidebar.file_uploader("Image (JPG, PNG)", type=["jpg", "png", "jpeg"])

st.sidebar.header("2. Modèle")
model_option = st.sidebar.selectbox("Algorithme", ("K-Means", "MiniBatch K-Means", "DBSCAN"))

# Paramètres dynamiques selon le modèle
use_pca = st.sidebar.checkbox("Activer ACP (Pré-traitement)", value=False, help="Réduit le bruit avant clustering")

if model_option == "DBSCAN":
    st.sidebar.info("DBSCAN trouve le nombre de clusters tout seul.")
    eps_val = st.sidebar.slider("Epsilon (Sensibilité)", 0.01, 0.5, 0.05, 0.01, help="Plus c'est petit, plus il y a de clusters.")
    n_clusters = 5 # Valeur bidon pour l'init
else:
    n_clusters = st.sidebar.slider("Nombre de Clusters (K)", 2, 20, 4)
    eps_val = 0.05

# --- 5. LOGIQUE PRINCIPALE ---
if uploaded_file:
    X, original_shape, img_original = load_image(uploaded_file)
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(img_original, caption="Originale", use_container_width=True)

    if st.sidebar.button("Lancer la Segmentation", type="primary"):
        with st.spinner("Calcul en cours..."):
            # Instanciation
            if model_option == "MiniBatch K-Means":
                segmenter = SegmentationMiniBatch(n_clusters, use_pca)
            elif model_option == "DBSCAN":
                segmenter = SegmentationDBSCAN(n_clusters, use_pca, eps=eps_val)
            else:
                segmenter = SegmentationKMeans(n_clusters, use_pca)

            # Entraînement
            t0 = time.time()
            segmenter.fit(X)
            img_res = segmenter.reconstruct_image(original_shape)
            t1 = time.time()

            # Résultats
            k_final = segmenter.n_clusters_found
            
            with col2:
                st.image(img_res, caption=f"Résultat : {k_final} couleurs", use_container_width=True)
            
            st.success(f"Terminé en {t1-t0:.2f}s | Clusters trouvés : **{k_final}**")

            # --- BONUS : GRAPHIQUE 3D ---
            with st.expander("Voir la distribution 3D des clusters (Bonus)"):
                st.pyplot(plot_3d_clusters(X, segmenter.labels))

            # --- BONUS : TÉLÉCHARGEMENT ---
            # Convertir l'array numpy en image pour le download
            res_image_pil = Image.fromarray((img_res * 255).astype(np.uint8))
            buf = io.BytesIO()
            res_image_pil.save(buf, format="PNG")
            byte_im = buf.getvalue()

            st.download_button(
                label="📥 Télécharger l'image segmentée",
                data=byte_im,
                file_name="segmentation_result.png",
                mime="image/png"
            )
else:
    st.info("Veuillez charger une image pour commencer.")