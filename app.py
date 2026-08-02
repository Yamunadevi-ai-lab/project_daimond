import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import StandardScaler

# Set page config
st.set_page_config(page_title="Diamond Dynamics", layout="wide")

# Mappings for categorical variables
cut_map = {'Fair': 0, 'Good': 1, 'Very Good': 2, 'Premium': 3, 'Ideal': 4}
color_map = {'J': 0, 'I': 1, 'H': 2, 'G': 3, 'F': 4, 'E': 5, 'D': 6}
clarity_map = {'I1': 0, 'SI2': 1, 'SI1': 2, 'VS2': 3, 'VS1': 4, 'VVS2': 5, 'VVS1': 6, 'IF': 7}

@st.cache_resource
def load_resources():
    reg_model = None
    cluster_model = None
    scaler = None
    
    # Load Models
    if os.path.exists("models/best_regression_model.pkl"):
        with open("models/best_regression_model.pkl", "rb") as f:
            reg_model = pickle.load(f)
            
    if os.path.exists("models/clustering_model.pkl"):
        with open("models/clustering_model.pkl", "rb") as f:
            cluster_model = pickle.load(f)
            
    # Fit Scaler for Clustering (Workaround since scaler wasn't saved)
    # This ensures cluster predictions are valid
    if os.path.exists("data/diamonds.csv"):
        try:
            df = pd.read_csv("data/diamonds.csv")
            # Same preprocessing as main.py
            # 1. Clean
            cols = ['x', 'y', 'z']
            df[cols] = df[cols].replace(0, np.nan)
            df.dropna(subset=cols, inplace=True)
            
            # 2. Skewness / Feature Engineering
            df['carat'] = np.log1p(df['carat'])
            df['volume'] = df['x'] * df['y'] * df['z']
            
            # 3. Encoding
            df['cut'] = df['cut'].map(cut_map)
            df['color'] = df['color'].map(color_map)
            df['clarity'] = df['clarity'].map(clarity_map)
            
            # 4. Select features used for clustering
            # ['x', 'carat', 'z', 'y', 'volume', 'clarity', 'table', 'color', 'cut']
            features = ['x', 'carat', 'z', 'y', 'volume', 'clarity', 'table', 'color', 'cut']
            
            scaler = StandardScaler()
            scaler.fit(df[features])
        except Exception as e:
            print(f"Error preparing scaler: {e}")
            
    return reg_model, cluster_model, scaler

reg_model, cluster_model, scaler = load_resources()

def main():
    st.title("💎 Diamond Dynamics")
    st.write("Advanced Price Prediction & Market Segmentation")

    # --- Sidebar Inputs ---
    st.sidebar.header("Diamond Characteristics")
    
    carat = st.sidebar.number_input("Carat Weight", min_value=0.1, max_value=5.0, value=0.5, step=0.01)
    
    st.sidebar.subheader("Dimensions (mm)")
    col1, col2, col3 = st.sidebar.columns(3)
    x = col1.number_input("Length (x)", min_value=0.1, value=5.0)
    y = col2.number_input("Width (y)", min_value=0.1, value=5.0)
    z = col3.number_input("Depth (z)", min_value=0.1, value=3.0)
    
    st.sidebar.subheader("Quality")
    cut = st.sidebar.selectbox("Cut", options=list(cut_map.keys()), index=2)
    color = st.sidebar.selectbox("Color", options=list(color_map.keys()), index=3)
    clarity = st.sidebar.selectbox("Clarity", options=list(clarity_map.keys()), index=2)
    
    # Hidden/Advanced input for 'table' (required by model)
    with st.sidebar.expander("Advanced Options"):
        table = st.number_input("Table Width (%)", min_value=40.0, max_value=95.0, value=57.0)

    # Prepare Data Vector
    # Order matches main.py: ['x', 'carat', 'z', 'y', 'volume', 'clarity', 'table', 'color', 'cut']
    carat_log = np.log1p(carat)
    volume = x * y * z
    cut_encoded = cut_map[cut]
    color_encoded = color_map[color]
    clarity_encoded = clarity_map[clarity]
    
    input_data = pd.DataFrame([{
        'x': x,
        'carat': carat_log,
        'z': z,
        'y': y,
        'volume': volume,
        'clarity': clarity_encoded,
        'table': table,
        'color': color_encoded,
        'cut': cut_encoded
    }])

    # --- Tabs ---
    tab1, tab2 = st.tabs(["💰 Price Prediction", "📊 Cluster Analysis"])

    # Tab 1: Price Prediction
    with tab1:
        st.subheader("Predict Diamond Price")
        if st.button("Predict Price", type="primary"):
            if reg_model:
                try:
                    log_price = reg_model.predict(input_data)[0]
                    price_inr = np.expm1(log_price)
                    st.success(f"### Estimated Price: ₹{price_inr:,.2f}")
                except Exception as e:
                    st.error(f"Prediction Error: {e}")
            else:
                st.error("Regression Model not found.")

    # Tab 2: Cluster Prediction
    with tab2:
        st.subheader("Market Segmentation")
        if st.button("Identify Cluster"):
            if cluster_model and scaler:
                try:
                    # Scale inputs
                    input_scaled = scaler.transform(input_data)
                    cluster_id = cluster_model.predict(input_scaled)[0]
                    
                    st.info(f"### Assigned Cluster: {cluster_id}")
                    
                    # Interpretations based on training output (Step 76)
                    # Cluster 0: Price~12k, Carat~0.65, Cut~2.6 (VG/Prem), Color~3.5 (G), Clarity~2.5 (SI1/VS2) -> "Balanced / Standard"
                    # Cluster 1: Price~11k, Carat~0.33, Cut~3.2 (Prem/Ideal), Color~3.8 (G/F), Clarity~3.8 (VS2/VS1) -> "Budget / Small High Quality"
                    # Cluster 2: Price~13.6k, Carat~0.96, Cut~2.8 (VG), Color~2.1 (H), Clarity~2.3 (SI1) -> "Large / Premium"
                    
                    # Note: The 'price' means in Step 76 were log-prices? No, the training code printed df.groupby...mean(). 
                    # If df['price'] was log-transformed in handle_skewness, then these Means ARE log-prices.
                    # expm1(11.28) ~= 80k INR. expm1(12.7) ~= 330k INR. expm1(13.6) ~= 800k INR.
                    
                    if cluster_id == 0:
                        st.markdown("**Segment: Mid-Range / Balanced**\n\nDiamonds with decent size (approx 0.65ct) and very good quality.")
                    elif cluster_id == 1:
                        st.markdown("**Segment: Budget-Friendly / High Quality Small**\n\nSmaller diamonds (approx 0.33ct) but with excellent cut and clarity.")
                    elif cluster_id == 2:
                        st.markdown("**Segment: Premium / Large Stones**\n\nLarge diamonds (approx 1.0ct) commanding the highest prices, even with slightly lower color/clarity grades.")
                    
                except Exception as e:
                    st.error(f"Clustering Error: {e}")
            else:
                if not cluster_model:
                     st.error("Clustering Model not found.")
                if not scaler:
                     st.warning("Scaler could not be fit (Data file missing?). Scaling skipped (Predictions may be inaccurate).")
                     # Fallback
                     if cluster_model:
                         cluster_id = cluster_model.predict(input_data)[0]
                         st.info(f"Assigned Cluster: {cluster_id} (Unscaled)")

if __name__ == "__main__":
    main()
