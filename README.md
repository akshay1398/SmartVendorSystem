# 📦 Smart Vendor System

An ML-powered **Vendor Invoice Intelligence Portal** built with Streamlit. It ships two
business models behind one web UI:

1. **Freight Cost Prediction** — estimates the freight cost of a vendor invoice from its
   dollar amount, to support budgeting, forecasting and vendor negotiation.
2. **Invoice Risk Flagging** — classifies whether an invoice should be **flagged for
   manual approval** because of abnormal cost or delivery patterns, so clean invoices can
   be auto-approved.

## Features

- Streamlit portal with a sidebar model selector and one form per model.
- Freight prediction returns a live cost metric card.
- Invoice flagging returns either `Invoice requires Manual Approval` (risky) or
  `Invoice is Safe for Auto-Approval`.
- Models are trained offline, serialized with `joblib`, and loaded at inference time.
- Docker image ready for container deployment.

## Project Structure

```
SmartVendorSystem/
├── app.py                          # Streamlit UI (entry point)
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Container build (port 7860)
├── DATA/
│   ├── database.py                 # DB helper (placeholder)
│   └── inventory.db                # SQLite source data (not in git — ~400 MB)
├── FREIGHTPREDICTION/
│   ├── data_preprocessing.py       # Load, feature prep, train/test split
│   ├── model_evaluation.py         # 3 regressors + MAE / RMSE / R²
│   ├── train_model.py              # Picks best model by lowest MAE and saves it
│   └── models/predict_freight_model.pkl
├── INVOICEFLAGGING/
│   ├── data_preprocessing.py       # SQL aggregation, risk labelling, scaling
│   ├── model_evaluation.py         # Random Forest + GridSearchCV (F1)
│   ├── train_model.py              # Training pipeline
│   └── models/
│       ├── predict_flag_invoice.pkl
│       └── scaler.pkl
├── INFERENCE/
│   ├── predict_freight.py          # predict_freight_cost(input_data)
│   └── predict_invoice_flag.py     # predict_invoice_flag(input_data)
└── NOTEBOOKS/
    ├── FreightCostPredictio.ipynb  # EDA & prototyping — freight
    └── FlaggingVendorInvoice.ipynb # EDA & prototyping — flagging
```

## Tech Stack

| Layer           | Tools                                                    |
| --------------- | -------------------------------------------------------- |
| Language        | Python 3.11+                                             |
| Web / UI        | Streamlit                                                |
| Machine learning| scikit-learn (LinearRegression, DecisionTree, RandomForest, GridSearchCV, StandardScaler) |
| Data            | pandas, numpy, SQLite                                    |
| Serialization   | joblib                                                   |
| Deployment      | Docker                                                   |

## Models

### 1. Freight Cost (regression)

- **Target:** `Freight`
- **Feature:** `Dollars`
- **Candidates:** Linear Regression, Decision Tree (`max_depth=5`),
  Random Forest (`max_depth=6`)
- **Selection:** best model by lowest test MAE, saved to
  `FREIGHTPREDICTION/models/predict_freight_model.pkl`
- **Metrics reported:** MAE, RMSE, R²

### 2. Invoice Risk Flag (binary classification)

- **Target:** `flag_invoice` (1 = manual approval, 0 = safe)
- **Features:** `invoice_quantity`, `invoice_dollars`, `Freight`,
  `total_item_quantity`, `total_item_dollars`
- **Label rule** — an invoice is flagged when *either*:
  - `|invoice_dollars - total_item_dollars| > 5` (billed amount differs from the
    purchase total by more than $5), **or**
  - `avg_receiving_delay > 10` days
- **Model:** Random Forest Classifier tuned with `GridSearchCV`
  (`n_estimators` 100/200/300, `max_depth` None/4/5/6, `min_samples_split` 2/3/5,
  `min_samples_leaf` 1/2/5, `criterion` gini/entropy), 5-fold CV, optimized for **F1**
- **Artifacts:** `predict_flag_invoice.pkl` and the fitted `scaler.pkl`

## Getting Started

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv/Scripts/activate
pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

The portal opens at `http://localhost:8501`.

### 3. Docker

```bash
docker build -t smart-vendor-system .
docker run -p 7860:7860 smart-vendor-system
```

Then open `http://localhost:7860`.

## Inputs at a Glance

**Freight cost prediction**

| Field            | Example |
| ---------------- | ------- |
| Quantity         | 1200    |
| Invoice Dollars  | 18500   |

**Invoice risk flag**

| Field                 | Example |
| --------------------- | ------- |
| Invoice Quantity      | 50      |
| Freight               | 1.73    |
| Invoice Dollars       | 352.95  |
| Total Item Quantity   | 162     |
| Total Item Dollars    | 2476.00 |

## Retraining

Training reads from the SQLite database `DATA/inventory.db`, which is **not committed**
(git-ignored). To retrain, place the database there first, then:

```bash
cd FREIGHTPREDICTION && python train_model.py   # freight model
cd INVOICEFLAGGING   && python train_model.py   # invoice flag model + scaler
```

## Known Limitations

- **Absolute model paths.** `INFERENCE/predict_freight.py` and
  `INFERENCE/predict_invoice_flag.py` load their `.pkl` files from hardcoded Windows
  paths (`D:\ml\VendorSystemML\...`). Running locally or in Docker requires changing
  `MODEL_PATH` (or passing `load_model()` a path) to this repository's `models/`
  directory.
- `INVOICEFLAGGING/data_preprocessing.py` and `FREIGHTPREDICTION/train_model.py`
  likewise hardcode the database path.
- The invoice flag model was trained on scaled features, while
  `predict_invoice_flag()` passes raw inputs straight to the model; predictions are
  therefore not on the same scale the model was fitted on.
- `DATA/database.py` is a placeholder with no functions, and `plotly` is listed in
  `requirements.txt` but unused.

## License

No license file is included in this repository.
