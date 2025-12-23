import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from train_model import load_data, prepare_features, train_and_evaluate


st.set_page_config(
    page_title="House Price Prediction",
    layout="wide",
)

# Lightweight styling for a cleaner UI
CARD_CSS = """
<style>
.metric-card {
  padding: 12px 16px;
  border-radius: 10px;
  border: 1px solid #e8e8e8;
  background: #fdfdfd;
  box-shadow: 0 4px 14px rgb(0 0 0 / 6%);
  margin-bottom: 12px;
}
.accent {
  color: #0f766e;
  font-weight: 700;
}
.pill {
  display: inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  background: #ecfdf3;
  color: #166534;
  font-size: 12px;
  margin-right: 6px;
}
</style>
"""
st.markdown(CARD_CSS, unsafe_allow_html=True)


def load_artifacts():
    model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    preprocessor = joblib.load(ARTIFACTS_DIR / "preprocessor.joblib") if (
        ARTIFACTS_DIR / "preprocessor.joblib"
    ).exists() else None

    metrics: Optional[dict] = None
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return model, preprocessor, metrics


def format_inr(value: float) -> str:
    return f"₹{value:,.0f}"


def get_options(df: Optional[pd.DataFrame], column: str, fallback: list[str]) -> list[str]:
    """Return unique non-null options from df[column] or fallback list."""
    if df is not None and column in df.columns:
        opts = sorted(df[column].dropna().astype(str).unique().tolist())
        return opts if opts else fallback
    return fallback


def _parse_total_sqft(value) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if "-" in text:
        parts = text.split("-")
        try:
            nums = [float(p) for p in parts]
            return float(np.mean(nums))
        except ValueError:
            return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def _parse_bhk(text) -> float:
    if pd.isna(text):
        return np.nan
    parts = str(text).split()
    try:
        return float(parts[0])
    except (ValueError, IndexError):
        return np.nan


def enrich_for_viz(df: pd.DataFrame) -> pd.DataFrame:
    """Add cleaned sqft and bhk columns for plotting."""
    df = df.copy()
    if "total_sqft_clean" not in df.columns and "total_sqft" in df.columns:
        df["total_sqft_clean"] = df["total_sqft"].apply(_parse_total_sqft)
    if "bhk" not in df.columns and "size" in df.columns:
        df["bhk"] = df["size"].apply(_parse_bhk)
    return df


def main():
    st.title("🏠 House Price Prediction")
    st.write(
        "End-to-end ML app for the provided Bengaluru house price dataset. "
        "Upload your dataset, train a model, and get real-time price predictions."
    )

    st.sidebar.header("Configuration")

    # Dataset selection / upload
    st.sidebar.subheader("Dataset")
    uploaded_file = st.sidebar.file_uploader(
        "Upload Kaggle-style CSV", type=["csv"], help="Must contain SalePrice and feature columns."
    )

    use_default = st.sidebar.checkbox(
        f"Use default dataset at `{DEFAULT_DATA_PATH.name}` if available",
        value=True,
    )

    if uploaded_file is not None:
        df_raw = pd.read_csv(uploaded_file)
        current_data_path = None
    else:
        current_data_path = DEFAULT_DATA_PATH if use_default else None
        df_raw = None
        if current_data_path is not None and current_data_path.exists():
            df_raw = load_data(current_data_path)

    # Tabs: Data, Train, Predict, Visualize
    tab_data, tab_train, tab_predict, tab_viz = st.tabs(
        ["📂 Data", "🧠 Train Model", "📈 Predict", "📊 Visualize"]
    )

    with tab_data:
        st.subheader("Dataset Overview")
        if df_raw is None:
            st.info(
                "Upload a CSV file in the sidebar, or place `data.csv` in this folder "
                "and tick 'Use default dataset'."
            )
        else:
            st.write("Shape:", df_raw.shape)
            st.dataframe(df_raw.head())
            st.markdown("**Basic Statistics (numeric features)**")
            st.dataframe(df_raw.select_dtypes(include=[np.number]).describe().T)

    with tab_train:
        st.subheader("Train / Retrain Model")
        st.write(
            "This trains a Random Forest regressor with preprocessing "
            "(scaling numeric features and one-hot encoding categorical ones)."
        )

        if st.button("Train model now"):
            # If uploaded file exists in-memory, save to temporary path for training
            if uploaded_file is not None:
                temp_path = ARTIFACTS_DIR / "uploaded_data.csv"
                temp_path.parent.mkdir(exist_ok=True)
                pd.read_csv(uploaded_file).to_csv(temp_path, index=False)
                data_path = temp_path
            elif current_data_path is not None:
                data_path = current_data_path
            else:
                data_path = None

            if data_path is None or not Path(data_path).exists():
                st.error("No valid dataset found. Please upload a CSV or provide `data.csv`.")
            else:
                with st.spinner("Training model..."):
                    train_and_evaluate(data_path=Path(data_path))
                st.success("Training completed! Artifacts saved in `artifacts/`.")

        model, preprocessor, metrics = load_artifacts()

        st.markdown("### Latest Metrics")
        if metrics is None:
            st.info("No metrics found yet. Train a model to see evaluation results.")
        else:
            col1, col2 = st.columns(2)
            col1.markdown(
                f"""<div class="metric-card"><div class="pill">RMSE</div>
                <div class="accent">{metrics.get('RMSE', 0):,.0f}</div></div>""",
                unsafe_allow_html=True,
            )
            col2.markdown(
                f"""<div class="metric-card"><div class="pill">R²</div>
                <div class="accent">{metrics.get('R2', 0):.3f}</div></div>""",
                unsafe_allow_html=True,
            )

    with tab_predict:
        st.subheader("Predict House Price")

        model, preprocessor, _ = load_artifacts()

        if model is None or preprocessor is None:
            st.warning("No trained model found. Please train a model in the 'Train Model' tab first.")
            return

        st.markdown("#### Manual Input")
        col_left, col_right = st.columns(2)

        with col_left:
            total_sqft = st.number_input("Total Sqft", min_value=200.0, value=1200.0, step=50.0)
            bhk = st.number_input("BHK (bedrooms)", min_value=1, value=2, step=1)

        # Categorical choices: pull from current dataset if available, else fallback defaults
        default_cats = {
            "location": ["Whitefield", "Electronic City Phase II", "Sarjapur Road", "Indira Nagar"],
        }
        location_opts = get_options(df_raw, "location", default_cats["location"])

        with col_right:
            location = st.selectbox("Location", location_opts)

        predict_btn = st.button("Predict price", use_container_width=True, type="primary")

        if predict_btn:
            input_dict = {
                "total_sqft_clean": total_sqft,
                "bhk": bhk,
                "location": location,
            }

            X_input = pd.DataFrame([input_dict])
            X_proc = preprocessor.transform(X_input)
            pred = model.predict(X_proc)[0]
            # Dataset price is in lakhs; convert to rupees for display
            pred_rupees = pred * 100000
            st.markdown(
                f"""
                <div class="metric-card">
                  <div class="pill">Estimated Price</div>
                  <div class="accent" style="font-size:22px;">{format_inr(pred_rupees)}</div>
                  <div style="color:#6b7280;font-size:13px;">(model output shown in INR)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### (Optional) Batch Prediction")
        batch_file = st.file_uploader(
            "Upload CSV for batch prediction (must include: total_sqft, size, location).",
            type=["csv"],
            key="batch_uploader",
        )

        if batch_file is not None:
            df_batch = pd.read_csv(batch_file)
            st.write("Preview of uploaded data:")
            st.dataframe(df_batch.head())

            if st.button("Run batch prediction"):
                df_batch = df_batch.copy()
                if "total_sqft_clean" not in df_batch.columns and "total_sqft" in df_batch.columns:
                    df_batch["total_sqft_clean"] = pd.to_numeric(df_batch["total_sqft"], errors="coerce")
                if "bhk" not in df_batch.columns and "size" in df_batch.columns:
                    df_batch["bhk"] = (
                        df_batch["size"]
                        .astype(str)
                        .str.split()
                        .str[0]
                        .astype(float)
                    )

                missing_cols = [
                    col for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES if col not in df_batch.columns
                ]
                if missing_cols:
                    st.error(f"Batch file is missing required columns: {missing_cols}")
                else:
                    X = df_batch[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
                    X_proc = preprocessor.transform(X)
                    preds = model.predict(X_proc)
                    preds_rupees = preds * 100000  # convert lakhs to rupees
                    df_result = df_batch.copy()
                    df_result["PredictedPriceINR"] = preds_rupees
                    st.success("Batch prediction finished.")
                    st.dataframe(df_result.head())

    with tab_viz:
        st.subheader("Explore Data (visualizations)")
        if df_raw is None:
            st.info("Upload a CSV or enable the default dataset to see charts.")
        else:
            df_viz = enrich_for_viz(df_raw)
            # Drop rows with missing for cleaner plots
            df_viz = df_viz.dropna(subset=["price", "total_sqft_clean", "bhk", "location"])

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Price distribution (lakhs)**")
                hist = (
                    alt.Chart(df_viz)
                    .mark_bar(opacity=0.8)
                    .encode(
                        x=alt.X("price:Q", bin=alt.Bin(maxbins=40), title="Price (lakhs)"),
                        y=alt.Y("count()", title="Count"),
                    )
                    .properties(height=260)
                )
                st.altair_chart(hist, use_container_width=True)

            with col2:
                st.markdown("**Sqft vs Price, colored by BHK**")
                scatter = (
                    alt.Chart(df_viz)
                    .mark_circle(opacity=0.6)
                    .encode(
                        x=alt.X("total_sqft_clean:Q", title="Total Sqft (clean)"),
                        y=alt.Y("price:Q", title="Price (lakhs)"),
                        color=alt.Color("bhk:Q", title="BHK"),
                        tooltip=["total_sqft_clean", "price", "bhk", "location"],
                    )
                    .interactive()
                    .properties(height=260)
                )
                st.altair_chart(scatter, use_container_width=True)

            st.markdown("**Top 12 locations by median price (lakhs)**")
            top_loc = (
                df_viz.groupby("location")["price"]
                .median()
                .sort_values(ascending=False)
                .head(12)
                .reset_index()
            )
            bar = (
                alt.Chart(top_loc)
                .mark_bar()
                .encode(
                    x=alt.X("price:Q", title="Median Price (lakhs)"),
                    y=alt.Y("location:N", sort="-x", title="Location"),
                    tooltip=["location", "price"],
                )
                .properties(height=360)
            )
            st.altair_chart(bar, use_container_width=True)

            st.markdown("**Model fit: actual vs predicted (lakhs)**")
            model, preprocessor, _ = load_artifacts()
            if model is None or preprocessor is None:
                st.info("Train the model to see prediction diagnostics.")
            else:
                try:
                    X_all = df_viz[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
                    X_proc = preprocessor.transform(X_all)
                    preds = model.predict(X_proc)
                    df_fit = df_viz.copy()
                    df_fit["pred"] = preds
                    scatter_fit = (
                        alt.Chart(df_fit)
                        .mark_circle(opacity=0.55)
                        .encode(
                            x=alt.X("price:Q", title="Actual (lakhs)"),
                            y=alt.Y("pred:Q", title="Predicted (lakhs)"),
                            tooltip=["price", "pred", "total_sqft_clean", "bhk", "location"],
                        )
                        .interactive()
                        .properties(height=260)
                    )
                    line45 = (
                        alt.Chart(pd.DataFrame({"price": [df_fit["price"].min(), df_fit["price"].max()]}))
                        .mark_line(color="#94a3b8")
                        .encode(x="price:Q", y="price:Q")
                    )
                    st.altair_chart(scatter_fit + line45, use_container_width=True)
                except Exception as exc:  # pragma: no cover
                    st.warning(f"Could not compute prediction diagnostics: {exc}")


if __name__ == "__main__":
    main()


