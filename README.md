# ReneWind: Wind Turbine Failure Prediction

A Streamlit app that predicts generator failures of wind turbines from 40 ciphered sensor readings (V1 … V40).

- **Pipeline:** one scikit-learn Pipeline (`renewind_pipeline.joblib`): median imputation → standard scaling → ensemble of 5 neural networks (128-64-32, Batch Normalization, Dropout 0.3).
- **Decision threshold:** tuned with 5-fold cross-validation to maximize failure recall while keeping precision ≥ 94%. Adjustable in the app.
- Upload a CSV with columns `V1`…`V40` (optional `Target` to score the model) or enter one reading by hand.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository (`app.py`, `renewind_pipeline.py`, `renewind_pipeline.joblib`, `config.json`, `requirements.txt`, `sample.csv`).
2. Go to share.streamlit.io, sign in with GitHub, choose **Create app**, pick the repository and `app.py`. Under **Advanced settings** choose Python 3.12, then **Deploy**.
