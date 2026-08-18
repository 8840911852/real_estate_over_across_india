import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
import pickle

try:
    from xgboost import XGBRegressor
    use_xgb = True
    print("ℹ️ XGBoost available, using 3-model ensemble")
except ImportError:
    use_xgb = False
    print("ℹ️ XGBoost not available, using HGB + RF ensemble")

# =========================
# 1. Load Dataset
# =========================
print("ℹ️ Loading dataset...")
df = pd.read_csv("e:\\real_estate\\house_prices.csv")
print(f"ℹ️ Dataset loaded: shape={df.shape}")

# =========================
# 2. Clean Column Names
# =========================
df.columns = df.columns.str.strip().str.lower()
df.columns = df.columns.str.replace(" ", "_")
df.columns = df.columns.str.replace("(", "", regex=False)
df.columns = df.columns.str.replace(")", "", regex=False)

print("Columns:", df.columns)

# =========================
# 3. Drop Useless Columns
# =========================
df = df.drop([
    'index', 'title', 'description', 'society', 'dimensions'
], axis=1, errors='ignore')

# =========================
# 4. Clean Numeric Columns
# =========================

# price clean
df['price_in_rupees'] = pd.to_numeric(df['price_in_rupees'], errors='coerce')

# area clean (extract numbers)
if 'carpet_area' in df.columns:
    df['carpet_area'] = df['carpet_area'].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)

if 'super_area' in df.columns:
    df['super_area'] = df['super_area'].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)

# =========================
# 5. Handle Missing Values
# =========================

# numeric → mean
for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].mean())

# categorical → mode
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# =========================
# 6. Feature Engineering + Categorical Compression
# =========================
# drop redundant column if exists
for c in ['amountin_rupees']:
    if c in df.columns:
        df = df.drop(columns=c)

if 'year_build' in df.columns:
    df['property_age'] = 2026 - df['year_build']

if 'super_area' in df.columns and 'carpet_area' in df.columns:
    df['area_diff'] = df['super_area'] - df['carpet_area']
    # df['price_per_sqft'] = df['price_in_rupees'] / (df['super_area'].replace(0, np.nan))  # REMOVED: target leakage!
    # df['price_per_sqft'] = df['price_per_sqft'].replace([np.inf, -np.inf], np.nan).fillna(df['price_per_sqft'].median())

if 'bathroom' in df.columns and 'balcony' in df.columns:
    df['bath_balcony'] = df['bathroom'] + df['balcony']

# limit high-cardinality categorical columns
if 'location' in df.columns:
    top_loc = df['location'].value_counts().nlargest(25).index
    df['location'] = df['location'].where(df['location'].isin(top_loc), other='other')

# encode categoricals with low dimension
for col in df.select_dtypes(include='object').columns:
    nunique = df[col].nunique()
    if nunique <= 8:
        df = pd.get_dummies(df, columns=[col], drop_first=True)
    else:
        df[col] = df[col].astype('category').cat.codes

print(f"ℹ️ After encoding: shape={df.shape}")


QUICK_MODE = False
if QUICK_MODE:
    sample_frac = 0.25
    print(f"⚡ Quick mode ON: using {sample_frac*100:.0f}% data for fast run")
    df = df.sample(frac=sample_frac, random_state=42)
    print(f"⚡ Sampled dataset shape={df.shape}")

# =========================
# 7. Features & Target
# =========================
target = 'price_in_rupees'

if target not in df.columns:
    print("❌ Target not found")
    print(df.columns)
    exit()

X = df.drop(target, axis=1)
# log-transform target to stabilize variance
y = np.log1p(df[target])

# remove outliers (1% and 99% percentiles)
q_low = y.quantile(0.01)
q_high = y.quantile(0.99)
mask = (y >= q_low) & (y <= q_high)
df = df[mask]
X = X[mask]
y = y[mask]
print(f"ℹ️ After outlier removal: shape={df.shape}")

# =========================
# 8. Train Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# scale features for better convergence
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# X_train, _, y_train, _ = train_test_split(X_train, y_train, train_size=0.3, random_state=42)

# =========================
# 9. Model Training
# =========================
print("🔥 Training HGB...")
hgb = HistGradientBoostingRegressor(
    max_iter=500,
    learning_rate=0.03,
    max_depth=18,
    random_state=42
)
hgb.fit(X_train, y_train)

print("🔥 Training RF...")
rf = RandomForestRegressor(
    n_estimators=150,
    max_depth=20,
    min_samples_leaf=3,
    n_jobs=-1,
    random_state=42
)
rf.fit(X_train, y_train)

if use_xgb:
    print("🔥 Training XGB...")
    xgb = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=10,
        random_state=42
    )
    xgb.fit(X_train, y_train)

print("✅ Ensemble Trained")

# =========================
# 10. Prediction + Metrics
# =========================
log_pred_hgb = hgb.predict(X_test)
log_pred_rf = rf.predict(X_test)
log_pred = (log_pred_hgb + log_pred_rf) / 2

if use_xgb:
    log_pred_xgb = xgb.predict(X_test)
    log_pred = (log_pred + log_pred_xgb) / 2  # average of 3 models

pred = np.expm1(log_pred)
true = np.expm1(y_test)

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
print(f"R2: {r2_score(true, pred):.4f}")
print(f"MAE: {mean_absolute_error(true, pred):.2f}")
rmse = np.sqrt(mean_squared_error(true, pred))
print(f"RMSE: {rmse:.2f}")

# =========================
# 11. Save Model
# =========================
training_columns = X.columns.tolist()
top_loc = []
if 'location' in df.columns:
    top_loc = df['location'].value_counts().nlargest(25).index.tolist()

models = {'hgb': hgb, 'rf': rf, 'scaler': scaler, 'training_columns': training_columns, 'top_loc': top_loc}
if use_xgb:
    models['xgb'] = xgb
with open("saved_model.pkl", "wb") as f:
    pickle.dump(models, f)

print("🔥 Ensemble Model Saved Successfully!")


print(df['price_in_rupees'].describe())
