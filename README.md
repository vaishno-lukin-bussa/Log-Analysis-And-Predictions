# Log Forecasting and Analysis with LSTM

This project provides tools for **log parsing, trend analysis, and forecasting of log event counts** using **LSTM (Long Short-Term Memory) neural networks**.  

It includes:

- **A FastAPI based code** (`main.py`) for serving historical + forecasted data (Grafana-ready JSON API).
- **Multiple Streamlit applications** (`model1.py`, `model2.py`, `model3.py`) for interactive log forecasting, visualization, and keyword-based predictions.
- **Support for `.log`, `.txt`, and `.csv` log formats**.
- **Monthly forecasts for multiple distinct log messages** with customizable input queries.

---
