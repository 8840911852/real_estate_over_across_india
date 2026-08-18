import pickle
import pandas as pd
import numpy as np

# =========================
# Load model
# =========================
with open('saved_model.pkl', 'rb') as f:
    models = pickle.load(f)

hgb = models['hgb']
rf = models['rf']
scaler = models['scaler']
training_columns = models['training_columns']
top_loc = models['top_loc']

use_xgb = 'xgb' in models
if use_xgb:
    xgb = models['xgb']

# =========================
# Preprocess function
# =========================
def preprocess(df):

    # clean columns
    df.columns = df.columns.str.strip().str.lower()
    df.columns = df.columns.str.replace(" ", "_")
    df.columns = df.columns.str.replace("(", "", regex=False)
    df.columns = df.columns.str.replace(")", "", regex=False)

    # drop useless
    df = df.drop(['index','title','description','society','dimensions'], axis=1, errors='ignore')

    # numeric clean
    for col in ['carpet_area','super_area']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)

    # fill missing
    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].fillna(df[col].mean())

    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    # feature engineering
    if 'bathroom' in df.columns and 'balcony' in df.columns:
        df['bath_balcony'] = df['bathroom'] + df['balcony']

    # location handling
    if 'location' in df.columns:
        df['location'] = df['location'].where(df['location'].isin(top_loc), 'other')

    # encoding SAME as training
    for col in df.select_dtypes(include='object').columns:
        nunique = df[col].nunique()
        if nunique <= 8:
            df = pd.get_dummies(df, columns=[col], drop_first=True)
        else:
            df[col] = df[col].astype('category').cat.codes

    # match columns
    df = df.reindex(columns=training_columns, fill_value=0)

    # 🔥 IMPORTANT FIX
    df = df.fillna(0)

    return df

# =========================
# USER INPUT (CHANGE HERE)
# =========================
def predict_price(input_data):
    df = pd.DataFrame([input_data])

    X_new = preprocess(df)

    # scale
    X_new = scaler.transform(X_new)

    # predict
    log_pred1 = hgb.predict(X_new)
    log_pred2 = rf.predict(X_new)

    log_pred = (log_pred1 + log_pred2) / 2

    if use_xgb:
        log_pred3 = xgb.predict(X_new)
        log_pred = (log_pred + log_pred3) / 2

    pred = np.expm1(log_pred)

    return float(pred[0] * 1000)

