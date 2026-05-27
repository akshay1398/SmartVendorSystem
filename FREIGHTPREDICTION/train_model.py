import joblib
from pathlib import Path
from data_preprocessing import load_vendor_invoice_data, prepare_feature, split_data
from model_evaluation import train_linear_regression, train_desicion_tree, train_random_forest, evaluate_model

def main():
    db_path = r"D:\ml\VendorSystemML\DATA\inventory.db"
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    df = load_vendor_invoice_data(db_path)  # Load Data

    # Prepare Feature
    x, y = prepare_feature(df)
    x_train, x_test, y_train, y_test = split_data(x, y)

    # Train Model
    lr_model = train_linear_regression(x_train, y_train)
    dt_model = train_desicion_tree(x_train, y_train)
    rf_model = train_random_forest(x_train, y_train)

    # Evaluate Model
    results = []

    results.append(
        evaluate_model(
            lr_model,
            x_test,
            y_test,
            "Linear Regression"
        )
    )

    results.append(
        evaluate_model(
            dt_model,
            x_test,
            y_test,
            "Desicion Tree Regression"
        )
    )

    results.append(
        evaluate_model(
            rf_model,
            x_test,
            y_test,
            "Random Forest Regression"
        )
    )

    # select best model
    best_model_info = min(results, key=lambda x: x['mae'])
    best_model_name = best_model_info['model_name']

    best_model = {
        "Linear Regression": lr_model,
        "Disicion Tree Regression": dt_model,
        "Random Forest Regression": rf_model
    }[best_model_name]

    # Save Model
    model_path = model_dir / "predict_freight_model.pkl"
    joblib.dump(best_model, model_path)

    print(f"\nBest Model Saved: {best_model_name}")
    print(f"Model Path: {model_path}")

if __name__ == "__main__":
    main()