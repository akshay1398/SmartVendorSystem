from model_evaluation import train_random_forest, evaluate_classification
from data_preprocessing import scale_feature, split_data, load_invoice_data, apply_label
import joblib

FEATURES = ['invoice_quantity','invoice_dollars','Freight','total_item_quantity','total_item_dollars']
TARGET = 'flag_invoice'

def main():

    df = load_invoice_data()
    df = apply_label(df)

    x_train, x_test, y_train, y_test = split_data(df, FEATURES, TARGET)
    x_train_scaled, x_test_scaled = scale_feature(x_train, x_test, 'models/scaler.pkl')


    grid_search = train_random_forest(x_train_scaled, y_train)

    evaluate_classification(
        grid_search.best_estimator_,
        x_test_scaled,
        y_test,
        "Random Forest Classifier"
    )

    joblib.dump(grid_search.best_estimator_,'models/predict_flag_invoice.pkl')
    print("Done")

if __name__ == '__main__':
    main()