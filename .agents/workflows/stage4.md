---
description: Stage 4 — Run spatial evaluation and generate metrics tables, SHAP plots, and PM2.5 maps
---

# Stage 4: Spatial Evaluation & Visualization

1. Read `bangladesh-pm25-ml/GEMINI.md` and ensure `.venv` is used for all execution.
2. Implement or verify `bangladesh-pm25-ml/src/05_evaluate_spatial.py`:
   - Load processed data from `bangladesh-pm25-ml/data/processed/` and trained models from `bangladesh-pm25-ml/models/`.
   - Compute spatial cross-validation / evaluation metrics tables.
   - Generate SHAP / feature importance plots and spatial PM2.5 maps into `bangladesh-pm25-ml/outputs/`.
3. Execute evaluation using `.venv`:
   - `bangladesh-pm25-ml/.venv/Scripts/python.exe bangladesh-pm25-ml/src/05_evaluate_spatial.py`
4. Verify generated tables, plots, and maps in `bangladesh-pm25-ml/outputs/` and summarize key findings.
