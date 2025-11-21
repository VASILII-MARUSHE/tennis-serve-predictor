import pandas as pd
import numpy as np
import copy
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer


def preprocess_data(match: pd.DataFrame) -> pd.DataFrame:
    # Убираем нереалистичные значения serve_success
    df = match[(match['serve_success'] >= 0) & (match['serve_success'] <= 1)].copy()

    num_cols = df.select_dtypes(include=["float64", "int64"]).columns

    # KNN импутация после масштабирования
    num_transformer = Pipeline(steps=[
        ('scaler', MinMaxScaler(feature_range=(0, 1))),
        ("imputer", KNNImputer(n_neighbors=5))
    ])

    preprocessor = ColumnTransformer(transformers=[("num", num_transformer, num_cols)])
    df_imputed = preprocessor.fit_transform(df)
    df_imp = pd.DataFrame(df_imputed, columns=num_cols, index=df.index)

    # Квантильная коррекция — сохраняем исходные распределения
    cols_to_impute = ['tour_round', 'stat_a', 'stat_b', 'stat_c', 'stat_d',
                      'stat_e', 'stat_g', 'stat_j', 'stat_q', 'rank']

    df_new = copy.deepcopy(df)
    for col in cols_to_impute:
        if col not in df_imp.columns:
            continue
        mask = df[col].isna()
        if not mask.any():
            continue
        probs = df_imp.loc[mask, col].values
        non_missing = df_new[col].dropna().values
        imputed_vals = np.quantile(non_missing, probs, method="closest_observation")
        df_new.loc[mask, col] = imputed_vals

    return df_new