# Reliability-Aware Stock Prediction
When Not to Trade - ML Lab project (Arjun Sriram, Asvitha S)

## Deep-learning models and app (Asvitha)
- GRU, LSTM and attention-GRU on 20-day windows of 17 technical features (src/prep.py, src/models_dl.py, src/attention.py).
- Train: python train_gru.py, then python train_attn.py. Checks: python check_alignment.py, python check_reliability.py.
- App: python -m streamlit run app/app.py (run from the repo root; needs streamlit and plotly).
- Result: all models are at chance on the test period (accuracy 47.8-49.8% vs always-UP 48.6%); the reliability filter does not beat random selection (p = 0.85).
