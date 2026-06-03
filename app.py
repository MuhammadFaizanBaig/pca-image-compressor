import streamlit as st
import cv2
import numpy as np
import urllib.request
from sklearn.decomposition import PCA

# --- APP KEY HEADINGS ---
st.title("🎨 RGB Image Compression using PCA")
st.write("Internet se kisi bhi image ka URL daalain aur check karain k PCA use kaise compress karta hy!")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Settings")
# User slider se components select karega (1 se 200 tak)
n_components = st.sidebar.slider("Select Number of PCA Components", min_value=5, max_value=200, value=50, step=5)

# Default image URL agar user apna na daalna chahe
default_url = "https://images.unsplash.com/photo-1541647376583-8934aaf3448a?w=500"
image_url = st.text_input("Enter Image URL Here:", value=default_url)

# --- IMAGE PROCESSING ---
if image_url:
    try:
        # Internet se image download karna
        with urllib.request.urlopen(image_url) as req:
            arr = np.asarray(bytearray(req.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Teeno channels alag karna
        R, G, B = cv2.split(img_rgb)

        # PCA setup aur apply karna
        pca_r = PCA(n_components=n_components)
        pca_g = PCA(n_components=n_components)
        pca_b = PCA(n_components=n_components)

        R_comp = pca_r.inverse_transform(pca_r.fit_transform(R))
        G_comp = pca_g.inverse_transform(pca_g.fit_transform(G))
        B_comp = pca_b.inverse_transform(pca_b.fit_transform(B))

        # Merge aur clean karna
        img_compressed = cv2.merge((R_comp, G_comp, B_comp))
        img_compressed = np.clip(img_compressed, 0, 255).astype(np.uint8)

        # Information bachi hui calculate karna (Sirf Red channel se andaza laga rahe hain)
        variance_saved = np.sum(pca_r.explained_variance_ratio_) * 100

        # --- DISPLAY RESULTS IN UI ---
        st.success(f"Mubarak ho! App ne {variance_saved:.2f}% Information mehfooz rakhi hy.")

        # Do columns banana taaky images aamny saamny dikhein
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(img_rgb, use_column_width=True)

        with col2:
            st.subheader(f"PCA Compressed ({n_components} Comp)")
            st.image(img_compressed, use_column_width=True)

    except Exception as e:
        st.error(f"Ohho! Image load nahi ho saki. Link check karain. Error: {e}")