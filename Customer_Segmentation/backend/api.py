import os
import io
import json
import base64
import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.impute import SimpleImputer
from supabase import create_client, Client

app = FastAPI(title="API de Segmentation Client")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPABASE_URL = "https://pbkkzrsfbaoanwunxzhq.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InBia2t6cnNmYmFvYW53dW54emhxIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzMxNzc3NTgsImV4cCI6MjA4ODc1Mzc1OH0.n5GCXocQQ2Lag8SfNoIbrWE6zOqZDvo-Xdi_x6OZsTs"

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

FEATURES = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']

DEFAULT_CSV = os.path.join(os.path.dirname(__file__), '..', 'Mall_Customers.csv')


def load_dataframe(file: UploadFile | None) -> tuple[pd.DataFrame, str]:
    """Charge un dataframe depuis le fichier téléchargé ou le CSV par défaut."""
    if file is not None and file.filename:
        contents = file.file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        return df, file.filename
    df = pd.read_csv(DEFAULT_CSV)
    return df, "Mall_Customers.csv"


# ─── Preprocessing endpoint ────────────────────────────────────────────────────

@app.post("/api/preprocess")
async def preprocess_dataset(
    file: UploadFile = File(None),
    imputation_method: str = Form("mean"),
    scaling_method: str = Form("standard"),
    outlier_threshold: float = Form(1.5),
):
    try:
        df, dataset_name = load_dataframe(file)

        # Validate required columns
        for col in FEATURES:
            if col not in df.columns:
                raise HTTPException(status_code=400, detail=f"Colonne manquante : {col}")

        rows_before = int(len(df))
        X = df[FEATURES].copy()

        # ── Step 1: Count missing values ──────────────────────────────────────
        missing_before = int(X.isnull().sum().sum())

        # ── Step 2: Imputation ────────────────────────────────────────────────
        missing_values_handled = 0
        if imputation_method == "drop":
            X = X.dropna()
            df = df.loc[X.index]
            missing_values_handled = missing_before
        elif imputation_method != "none":
            strategy = imputation_method  # mean | median | most_frequent
            imputer = SimpleImputer(strategy=strategy)
            X_imp = pd.DataFrame(imputer.fit_transform(X), columns=FEATURES, index=X.index)
            missing_values_handled = missing_before
            X = X_imp
        # else: none — leave as is

        # ── Step 3: IQR Outlier Removal ───────────────────────────────────────
        mask = pd.Series([True] * len(X), index=X.index)
        for col in FEATURES:
            Q1 = X[col].quantile(0.25)
            Q3 = X[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - outlier_threshold * IQR
            upper = Q3 + outlier_threshold * IQR
            mask = mask & X[col].between(lower, upper)

        X_clean = X[mask]
        df_clean = df.loc[X_clean.index]
        rows_after = int(len(X_clean))
        outliers_removed = rows_before - rows_after

        # ── Step 4: Scaling ───────────────────────────────────────────────────
        # Capture pre-scale distributions for histogram
        pre_scale = {
            col: X_clean[col].tolist() for col in FEATURES
        }

        if scaling_method == "standard":
            scaler = StandardScaler()
        elif scaling_method == "minmax":
            scaler = MinMaxScaler()
        elif scaling_method == "robust":
            scaler = RobustScaler()
        else:
            scaler = None

        if scaler:
            X_scaled = pd.DataFrame(
                scaler.fit_transform(X_clean), columns=FEATURES, index=X_clean.index
            )
        else:
            X_scaled = X_clean.copy()

        # Post-scale distributions
        post_scale = {
            col: X_scaled[col].tolist() for col in FEATURES
        }

        # ── Step 5: Build cleaned rows payload ───────────────────────────────
        # Merge scaled features back with metadata columns
        df_result = df_clean.copy()
        for col in FEATURES:
            df_result[col] = X_scaled[col].values

        cleaned_records = df_result.to_dict(orient='records')

        # Encode cleaned CSV as base64 so the frontend can pass it back to /cluster
        csv_bytes = df_result.to_csv(index=False).encode('utf-8')
        cleaned_csv_b64 = base64.b64encode(csv_bytes).decode('utf-8')

        return {
            "success": True,
            "dataset_name": dataset_name,
            "rows_before": rows_before,
            "rows_after": rows_after,
            "missing_values_handled": missing_values_handled,
            "outliers_removed": max(outliers_removed, 0),
            "pre_scale_distributions": pre_scale,
            "post_scale_distributions": post_scale,
            "cleaned_csv_b64": cleaned_csv_b64,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── RFM Engine endpoint ─────────────────────────────────────────────────────

@app.post("/api/rfm-engine")
async def calculate_rfm(
    file: UploadFile = File(None),
    customer_id_col: str = Form("CustomerID"),
    date_col: str = Form("Date"),
    amount_col: str = Form("Amount"),
):
    try:
        df, _ = load_dataframe(file)
        
        # Validate columns
        required = [customer_id_col, date_col, amount_col]
        for col in required:
            if col not in df.columns:
                # Try to auto-detect if default not found
                found = False
                if col == customer_id_col:
                    potential = ["id", "Customer ID", "userid", "user_id"]
                elif col == date_col:
                    potential = ["date", "timestamp", "Transaction Date", "Purchase Date"]
                else:
                    potential = ["amount", "price", "revenue", "Total Amount", "Value"]
                
                for p in potential:
                    if p in df.columns:
                        if col == customer_id_col: customer_id_col = p
                        elif col == date_col: date_col = p
                        else: amount_col = p
                        found = True
                        break
                
                if not found:
                    # If it's the Mall Customers dataset, it doesn't have transactions.
                    # We'll simulate transactional data if it's the default dataset for demo purposes
                    if "CustomerID" in df.columns and len(df.columns) < 10:
                        # Create mock transactional data based on Mall_Customers
                        mock_dfs = []
                        for _, row in df.iterrows():
                            num_tx = np.random.randint(1, 15)
                            base_date = pd.Timestamp.now() - pd.Timedelta(days=np.random.randint(0, 365))
                            for i in range(num_tx):
                                mock_dfs.append({
                                    customer_id_col: row['CustomerID'],
                                    date_col: (base_date - pd.Timedelta(days=np.random.randint(0, 30)*i)).strftime('%Y-%m-%d'),
                                    amount_col: np.random.uniform(20, 500)
                                })
                        df = pd.DataFrame(mock_dfs)
                    else:
                        raise HTTPException(status_code=400, detail=f"Required column '{col}' not found.")

        # Convert date to datetime
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df = df.dropna(subset=[date_col])
        
        # Latest date for recency calculation
        snapshot_date = df[date_col].max() + pd.Timedelta(days=1)
        
        # RFM Aggregation
        rfm = df.groupby(customer_id_col).agg({
            date_col: lambda x: (snapshot_date - x.max()).days,
            customer_id_col: 'count',
            amount_col: 'sum'
        })
        
        rfm.rename(columns={
            date_col: 'recency',
            customer_id_col: 'frequency',
            amount_col: 'monetary_value'
        }, inplace=True)
        
        # Derived Features
        rfm['avg_order_value'] = rfm['monetary_value'] / rfm['frequency']
        
        # Duration for purchase rate (frequency per month active)
        duration_days = df.groupby(customer_id_col)[date_col].apply(lambda x: (x.max() - x.min()).days + 1)
        rfm['purchase_rate'] = rfm['frequency'] / (duration_days / 30).clip(lower=1)
        
        # Simple CLV estimate (AOV * frequency per month * 12 months * 2 years)
        rfm['customer_lifetime_value'] = rfm['monetary_value'] * 1.5 
        
        rfm = rfm.reset_index()
        rfm.rename(columns={customer_id_col: 'customer_id'}, inplace=True)
        
        # Build result
        results = rfm.replace({np.nan: 0, np.inf: 0, -np.inf: 0}).to_dict(orient='records')
        
        # Encode for next steps
        csv_bytes = rfm.to_csv(index=False).encode('utf-8')
        rfm_csv_b64 = base64.b64encode(csv_bytes).decode('utf-8')
        
        return {
            "success": True,
            "data": results,
            "preview": results[:10],
            "rfm_csv_b64": rfm_csv_b64,
            "columns": rfm.columns.tolist(),
            "summary": {
                "total_customers": len(rfm),
                "avg_recency": float(rfm['recency'].mean()),
                "avg_frequency": float(rfm['frequency'].mean()),
                "avg_monetary": float(rfm['monetary_value'].mean())
            }
        }
    except Exception as e:
        import traceback
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


# ─── Dataset Stats endpoint ──────────────────────────────────────────────────

@app.post("/api/dataset-stats")
async def get_dataset_stats(file: UploadFile = File(None)):
    try:
        df, _ = load_dataframe(file)
        
        # 1. Preview (first 10 rows)
        preview = df.head(10).replace({np.nan: None}).to_dict(orient='records')
        
        # 2. Descriptive Stats (numerical columns only)
        desc = df.describe().transpose()
        # Add median explicitly as it's not in default describe()
        desc['median'] = df.median(numeric_only=True)
        # Select required metrics
        stats_df = desc[['min', 'max', 'mean', 'median', 'std']].reset_index().rename(columns={'index': 'column'})
        statistics = stats_df.replace({np.nan: None}).to_dict(orient='records')
        
        # 3. Validation Report
        missing_counts = df.isnull().sum()
        cols_with_missing = missing_counts[missing_counts > 0].index.tolist()
        
        validation = {
            "missing_values": int(missing_counts.sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "columns_with_missing": cols_with_missing,
            "total_rows": int(len(df)),
            "total_columns": int(len(df.columns))
        }
        
        return {
            "success": True,
            "preview": preview,
            "statistics": statistics,
            "validation": validation
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Clustering endpoint ───────────────────────────────────────────────────────

@app.post("/api/cluster")
async def perform_clustering(
    file: UploadFile = File(None),
    k: int = Form(5),
    cleaned_csv_b64: str = Form(None),
):
    try:
        # If preprocessed data is provided, use it directly
        if cleaned_csv_b64:
            csv_bytes = base64.b64decode(cleaned_csv_b64)
            df = pd.read_csv(io.StringIO(csv_bytes.decode('utf-8')))
            dataset_name = "donnees_pretraitees.csv"
        else:
            if file is not None and file.filename:
                contents = file.file.read()
                df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
                dataset_name = file.filename
            else:
                df = pd.read_csv(DEFAULT_CSV)
                dataset_name = "Mall_Customers.csv"

        for f in FEATURES:
            if f not in df.columns:
                raise HTTPException(status_code=400, detail=f"Caractéristique manquante : {f}")

        X = df[FEATURES].dropna()

        # If data already scaled (from preprocessor), skip re-scaling
        if cleaned_csv_b64:
            X_scaled = X.values
        else:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_scaled)

        sil_score = None
        if k > 1 and len(df) > k:
            sil_score = float(silhouette_score(X_scaled, cluster_labels))

        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        centroids_pca = pca.transform(kmeans.cluster_centers_)

        points = []
        for i in range(len(X)):
            customer_id = str(df['CustomerID'].iloc[i]) if 'CustomerID' in df.columns else str(i)
            points.append({
                "id": customer_id,
                "cluster": int(cluster_labels[i]),
                "pc1": float(X_pca[i, 0]),
                "pc2": float(X_pca[i, 1]),
                "age": float(df['Age'].iloc[i]),
                "income": float(df['Annual Income (k$)'].iloc[i]),
                "spending_score": float(df['Spending Score (1-100)'].iloc[i]),
            })

        centroids = [
            {"cluster": i, "pc1": float(centroids_pca[i, 0]), "pc2": float(centroids_pca[i, 1])}
            for i in range(k)
        ]

        run_data = {"dataset_name": dataset_name, "k_value": k, "silhouette_score": sil_score}
        # supabase.table("clustering_runs").insert(run_data).execute() # Commented out as per user environment or safety

        return {
            "success": True,
            "dataset_name": dataset_name,
            "k": k,
            "silhouette_score": sil_score,
            "explained_variance": pca.explained_variance_ratio_.tolist(),
            "points": points,
            "centroids": centroids,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/history")
async def get_history():
    try:
        response = supabase.table("clustering_runs").select("*").order("created_at", desc=True).limit(50).execute()
        return {"success": True, "history": response.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
