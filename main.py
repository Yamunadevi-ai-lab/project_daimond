
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import pickle
import os

def load_data(filepath="data/diamonds.csv"):
    try:
        # Load dataset
        df = pd.read_csv(filepath)
        
        # Print dataset shape and info
        print("Initial Shape:", df.shape)
        print("\nDataset Info:")
        print(df.info())
        
        # Check for missing values
        print("\nMissing Values:")
        print(df.isnull().sum())
        
        # Convert price from USD to INR
        df['price'] = df['price'] * 95
        
        # Replace 0 in x, y, z with NaN
        cols = ['x', 'y', 'z']
        df[cols] = df[cols].replace(0, np.nan)
        
        # Drop rows with invalid dimensions
        df.dropna(subset=cols, inplace=True)
        
        # Print the cleaned dataset shape
        print("\nCleaned Dataset Shape:", df.shape)
        
        return df
    
    except FileNotFoundError:
        print("Error: File not found at", filepath)
        return None

def perform_eda(df):
    """
    Performs exploratory data analysis on the cleaned dataset.
    """
    print("\n--- Starting EDA ---")
    
    # 1. Histogram of price (INR)
    plt.figure(figsize=(10, 6))
    sns.histplot(df['price'], kde=True)
    plt.title('Distribution of Price (INR)')
    plt.xlabel('Price (INR)')
    plt.ylabel('Frequency')
    plt.show()

    # 2. Histogram of carat
    plt.figure(figsize=(10, 6))
    sns.histplot(df['carat'], kde=True, color='green')
    plt.title('Distribution of Carat')
    plt.xlabel('Carat')
    plt.ylabel('Frequency')
    plt.show()

    # 3. Boxplot of price vs cut
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='cut', y='price', data=df)
    plt.title('Price vs Cut')
    plt.xlabel('Cut')
    plt.ylabel('Price (INR)')
    plt.show()

    # 4. Boxplot of price vs clarity
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='clarity', y='price', data=df)
    plt.title('Price vs Clarity')
    plt.xlabel('Clarity')
    plt.ylabel('Price (INR)')
    plt.show()

    # 5. Correlation heatmap for numerical features
    plt.figure(figsize=(10, 8))
    # Select numerical columns only
    numeric_df = df.select_dtypes(include=[np.number])
    # Drop 'Unnamed: 0' if it exists as it is just an index
    if 'Unnamed: 0' in numeric_df.columns:
        numeric_df = numeric_df.drop(columns=['Unnamed: 0'])
        
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.show()

def handle_skewness(df):
    """
    Checks skewness, applies log transformations, and prints results.
    """
    print("\n--- Handling Skewness ---")
    
    # specific columns of interest as per request + numerical
    numeric_df = df.select_dtypes(include=[np.number])
    if 'Unnamed: 0' in numeric_df.columns:
        numeric_df = numeric_df.drop(columns=['Unnamed: 0'])
    
    print("Original Skewness:")
    original_skew = numeric_df.skew()
    print(original_skew)
    
    # Apply log transformation to price (using log1p to avoid errors with 0, though price > 0 expected)
    df['price'] = np.log1p(df['price'])
    
    # Optionally apply log transformation to carat if needed (skew > 0.5 is a common threshold)
    if original_skew.get('carat', 0) > 0.5:
        print("\nApplying log transformation to 'carat' due to high skewness.")
        df['carat'] = np.log1p(df['carat'])
        
    print("\nSkewness after transformation:")
    # Re-calculate skewness on updated dataframe
    numeric_df_new = df.select_dtypes(include=[np.number])
    if 'Unnamed: 0' in numeric_df_new.columns:
        numeric_df_new = numeric_df_new.drop(columns=['Unnamed: 0'])
    print(numeric_df_new.skew())
    
    return df

def feature_engineering(df):
    """
    Creates new features based on existing columns.
    """
    print("\n--- Feature Engineering ---")
    
    # Volume
    df['volume'] = df['x'] * df['y'] * df['z']
    
    # Price per carat
    df['price_per_carat'] = df['price'] / df['carat']
    
    # Dimension ratio
    df['dimension_ratio'] = (df['x'] + df['y']) / (2 * df['z'])
    
    # Carat category (using quantiles for robust categorization)
    df['carat_category'] = pd.qcut(df['carat'], q=3, labels=['Low', 'Medium', 'High'])
    
    print("First 5 rows with new features:")
    print(df[['volume', 'price_per_carat', 'dimension_ratio', 'carat_category']].head())
    
    return df

def prepare_data(df):
    """
    Prepares data for machine learning: encoding and feature selection.
    """
    print("\n--- Preparing Data for ML ---")
    
    # Drop Unnamed: 0 if present
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
        
    # Ordinal Encoding
    # Cut: Fair (worst) -> Ideal (best)
    cut_map = {'Fair': 0, 'Good': 1, 'Very Good': 2, 'Premium': 3, 'Ideal': 4}
    # Color: J (worst) -> D (best)
    color_map = {'J': 0, 'I': 1, 'H': 2, 'G': 3, 'F': 4, 'E': 5, 'D': 6}
    # Clarity: I1 (worst) -> IF (best)
    clarity_map = {'I1': 0, 'SI2': 1, 'SI1': 2, 'VS2': 3, 'VS1': 4, 'VVS2': 5, 'VVS1': 6, 'IF': 7}
    
    df['cut'] = df['cut'].map(cut_map)
    df['color'] = df['color'].map(color_map)
    df['clarity'] = df['clarity'].map(clarity_map)
    
    print("Encoded Feature Sample (First 5 Rows):")
    # Show encoded columns and some context
    print(df[['cut', 'color', 'clarity']].head())
    
    # Feature Selection using Correlation Analysis
    # We define 'price' as target.
    # We must exclude 'price_per_carat' as it is derived from target (leakage).
    
    numeric_df = df.select_dtypes(include=[np.number])
    correlations = numeric_df.corr()['price'].abs().sort_values(ascending=False)
    
    print("\nCorrelations with Price:")
    print(correlations)
    
    # Select features with decent correlation (> 0.05) and exclude target/leakage
    features = correlations.index.tolist()
    final_feature_list = [f for f in features if f not in ['price', 'price_per_carat'] and correlations[f] > 0.05]
    
    print("\nFinal Feature List Used for Modeling:")
    print(final_feature_list)
    
    return df, final_feature_list

def train_models(df, features):
    """
    Trains multiple models, evaluates them, and saves the best one.
    """
    print("\n--- Training and Evaluating Models ---")
    
    X = df[features]
    y = df['price']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "KNN": KNeighborsRegressor(),
        "Neural Network": MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
    }
    
    results = []
    best_model_name = None
    best_model_score = -np.inf
    best_model_obj = None
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2 Score": r2
        })
        
        # Track best model (using R2)
        if r2 > best_model_score:
            best_model_score = r2
            best_model_name = name
            best_model_obj = model

    # Compare results
    results_df = pd.DataFrame(results)
    print("\nModel Evaluation Results:")
    print(results_df.sort_values(by="R2 Score", ascending=False))
    
    print(f"\nBest Model: {best_model_name} with R2 Score: {best_model_score:.4f}")
    
    # Save best model
    if not os.path.exists("models"):
        os.makedirs("models")
        
    model_path = "models/best_regression_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(best_model_obj, f)
    print(f"Saved best model to {model_path}")

def perform_clustering(df, features):
    """
    Performs KMeans clustering for market segmentation.
    """
    print("\n--- Performing Clustering ---")
    
    # Use selected features (excluding price)
    X = df[features]
    
    # Scale data (crucial for KMeans)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Determine optimal K using Silhouette Score (on a sample for speed)
    print("Determining optimal K (using Silhouette Score on sample)...")
    sample_indices = np.random.choice(X_scaled.shape[0], size=min(10000, X_scaled.shape[0]), replace=False)
    X_sample = X_scaled[sample_indices]
    
    best_k = 3
    best_score = -1
    
    for k in range(3, 6): # Testing K=3, 4, 5
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_sample)
        score = silhouette_score(X_sample, labels)
        print(f"K={k}, Silhouette Score={score:.4f}")
        if score > best_score:
            best_score = score
            best_k = k
            
    print(f"Optimal K selected: {best_k}")
    
    # Train final model
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled)
    
    # Interpretation
    print("\nCluster Interpretation (Mean Values):")
    # Include Price for interpretation even though not used for clustering
    interpretable_cols = ['price', 'carat', 'cut', 'color', 'clarity']
    print(df.groupby('cluster')[interpretable_cols].mean())
    
    # PCA for Visualization
    pca = PCA(n_components=2)
    components = pca.fit_transform(X_scaled)
    
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=components[:,0], y=components[:,1], hue=df['cluster'], palette='viridis', alpha=0.6)
    plt.title(f'Diamond Market Segments (K={best_k}) - PCA')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.show()
    
    # Save clustering model
    model_path = "models/clustering_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(kmeans, f)
    print(f"Saved clustering model to {model_path}")

def train():
    """
    Placeholder for training logic.
    """
    print("Loading data...")
    df = load_data()
    if df is not None:
        print("Data loaded successfully.")
        # Perform EDA on raw data
        # perform_eda(df)
        
        # Handle skewness
        df = handle_skewness(df)
        
        # Feature Engineering
        df = feature_engineering(df)
        
        # Data Preparation
        df, features = prepare_data(df)
        
        # Model Training
        train_models(df, features)
        
        # Clustering
        perform_clustering(df, features)
        
    # Add training code here
    pass

def evaluate():
    """
    Placeholder for evaluation logic.
    """
    print("Evaluating model...")
    # Add evaluation code here
    pass

if __name__ == "__main__":
    # Example usage
    train()
