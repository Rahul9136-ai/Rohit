@echo off
echo Installing dependencies...
python -m pip install -r requirements.txt

echo Running forecast with sample data and saving model...
python forecast_tool.py --train-data sample_history.csv --future-data sample_future.csv --output predictions.csv --show-metrics --save-model model.joblib

echo Running forecast again by loading saved model...
python forecast_tool.py --train-data sample_history.csv --future-data sample_future.csv --output predictions_loaded.csv --show-metrics --load-model model.joblib

echo Demo complete. Output files:
 echo predictions.csv
 echo predictions_loaded.csv
pause
