import joblib
import pandas as pd

MODEL_PATH = "D:\ml\VendorSystemML\INVOICEFLAGGING\models\predict_flag_invoice.pkl"

def load_model(model_path:str = MODEL_PATH):
    with open(model_path,'rb') as f:
        model = joblib.load(f)
    return model

def predict_invoice_flag(input_data):
    model = load_model()
    input_df = pd.DataFrame(input_data)
    input_df['Predicted_Flag']=model.predict(input_df).round()
    return input_df

if __name__ == '__main__':
    sample_data = {
        "invoice_quantity": [100, 50],
        "invoice_dollars": [20000, 5000],
        "Freight": [500, 100],
        "total_item_quantity": [95, 50],
        "total_item_dollars": [19990, 5000]
    }
    prediction = predict_invoice_flag(sample_data)

    print(prediction)