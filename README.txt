# MarketWise - Beginner setup

## What is included
- app.py: complete Streamlit application
- requirements.txt: Python packages

## Run locally
1. Install Python.
2. Open a terminal in this folder.
3. Run: pip install -r requirements.txt
4. Run: streamlit run app.py
5. Open the local URL shown by Streamlit.

## Run from Google Colab
1. Upload app.py to your Colab session, or create it using a notebook cell.
2. Run: !pip install -r requirements.txt
3. Start Streamlit:
   !streamlit run app.py --server.port 8501 > /content/marketwise_log.txt 2>&1 &
4. Start a public temporary tunnel in another cell:
   !npx localtunnel --port 8501
5. Open the https URL printed by LocalTunnel.

Note: LocalTunnel is a third-party temporary tunnel. Do not enter private information.
For a stable public demo, deploy the app from GitHub using Streamlit Community Cloud.

## Data note
The application creates clearly labelled simulated demo data the first time it runs.
Replace these records with prices you actually collect and verify before presenting
the application as a real local-price service.

## Model note
The app uses a Random Forest regression model with lag and rolling-price features.
It uses chronological testing and reports MAE, RMSE, R2, and a previous-day baseline.
The demo data is simulated, so model metrics are educational only and do not prove
real-world prediction accuracy.
