# scripts/train.py
import argparse
from src.data_loader import load_and_merge_data
from src.preprocessing import preprocess_data
from src.features import to_wide_format, create_features
from src.modeling import train_full_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="dir to data")
    parser.add_argument("--model-out", type=str, default="models/rf_models.pkl")
    args = parser.parse_args()

    print("Downloading data...")
    match = load_and_merge_data(args.data)
    print("Preprocessing data...")
    df_new = preprocess_data(match)
    print("Transforming data...")
    df_wide, _ = to_wide_format(df_new)
    print("Feature engineering...")
    X, y = create_features(df_wide, None)
    print("Training model...")
    train_full_pipeline(X, y, args.model_out)