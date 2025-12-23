## House Price Prediction – End-to-End ML App

This project is a small end-to-end machine learning system for **house price prediction** with a **web user interface** built using `streamlit`.

### 1. Dataset (from Kaggle)

You must download a Kaggle house price dataset manually (due to environment constraints). A good example:

- **Kaggle dataset**: *House Prices - Advanced Regression Techniques*
  - Slug: `house-prices-advanced-regression-techniques`
  - Typical file: `train.csv`

Place the CSV you want to use into this project folder and name it (for example) `data.csv`.

Minimum expected columns (based on common Kaggle house price datasets):

- `LotArea` – lot size in square feet  
- `OverallQual` – overall material and finish quality  
- `YearBuilt` – original construction date  
- `TotalBsmtSF` – total square feet of basement area  
- `GrLivArea` – above grade (ground) living area square feet  
- `FullBath` – full bathrooms above grade  
- `BedroomAbvGr` – number of bedrooms above basement level  
- `GarageCars` – size of garage in car capacity  
- `GarageArea` – size of garage in square feet  
- `SalePrice` – **target column** (house price)

> If your Kaggle dataset uses slightly different column names, update `config.py` accordingly.

### 2. How to set up

1. **Create a virtual environment (recommended)**  
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # on Windows PowerShell
   ```

2. **Install dependencies**  
   ```bash
   pip install -r requirements.txt
   ```

3. **Add your dataset**
   - Download CSV from Kaggle.
   - Save it into this folder as `data.csv` (or change the path in `config.py`).

4. **Train the model**
   ```bash
   python train_model.py
   ```
   This will:
   - Load and clean the data
   - Split into train/validation
   - Train a regression model
   - Save the model and preprocessing pipeline into `artifacts/`.

5. **Run the UI**
   ```bash
   streamlit run app.py
   ```

### 3. Features of the UI

- Upload a custom CSV or use the default Kaggle-based dataset.
- Inspect basic data statistics and feature distributions.
- Train or retrain a model from the interface.
- Enter house features manually and get **price predictions** in real time.
- Visualize:
  - Feature distributions
  - Actual vs. predicted prices (on validation data)

### 4. Tech stack

- **Backend / ML**: Python, `pandas`, `scikit-learn`, `numpy`, `joblib`
- **UI**: `streamlit`

### 5. Customization

- To change which features are used or how they are preprocessed, edit:
  - `config.py` – feature lists and paths
  - `train_model.py` – model definition and training
  - `app.py` – which inputs show up in the UI



