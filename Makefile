UV_RUN = uv run --locked
DEV_RUN = uv run --locked --group dev --extra serving

.PHONY: test lint typecheck data train eval backtest app manifest reproduce

test:
	$(DEV_RUN) pytest -q

lint:
	$(DEV_RUN) ruff check src/splits.py src/targets.py src/conformal.py src/selective.py src/validation_metrics.py src/risk.py src/backtest.py src/prediction_log.py src/settings.py src/serving.py src/data_validation.py tests scripts/generate_results.py scripts/write_data_manifest.py

typecheck:
	$(DEV_RUN) mypy

data:
	$(UV_RUN) --extra training python src/data.py
	$(UV_RUN) python src/features.py

train:
	$(UV_RUN) --extra training python src/models_classical.py
	$(UV_RUN) --extra training python train_gru.py
	$(UV_RUN) --extra training python train_attn.py

eval:
	PYTHONPATH=. $(UV_RUN) python scripts/generate_results.py

backtest:
	PYTHONPATH=. $(UV_RUN) python src/backtest.py

app:
	PYTHONPATH=. $(UV_RUN) --extra app python -m streamlit run app/app.py

manifest:
	PYTHONPATH=. $(UV_RUN) python scripts/write_data_manifest.py

# Rebuilds metrics from the frozen artifacts shipped in the project.
# It does not retrain models or claim fresh-clone re-ingestion/reproduction.
reproduce: test eval
