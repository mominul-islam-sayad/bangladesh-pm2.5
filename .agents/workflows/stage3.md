---
description: Stage 3 — Train Random Forest, XGBoost, SVR, and LSTM models
---

# Stage 3: Model Training

1. Read `bangladesh-pm25-ml/GEMINI.md` and ensure `.venv` is used for all execution.
2. Implement or verify `bangladesh-pm25-ml/src/04_train_models.py`:
   - Load the aligned 1 km / daily parquet dataset from `bangladesh-pm25-ml/data/processed/`.
   - Train **Random Forest**, **XGBoost**, **SVR**, and **LSTM** models.
   - Save trained model weights and preprocessing artifacts to `bangladesh-pm25-ml/models/`.
3. Execute training using `.venv`:
   - `bangladesh-pm25-ml/.venv/Scripts/python.exe bangladesh-pm25-ml/src/04_train_models.py`
4. Verify all expected model files are saved in `bangladesh-pm25-ml/models/` and summarize training metrics.
