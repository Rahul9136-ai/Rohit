Write-Host "Installing dependencies..."
python -m pip install -r requirements.txt

Write-Host "Running forecast with sample data and saving model..."
python forecast_tool.py --train-data sample_history.csv --future-data sample_future.csv --output predictions.csv --show-metrics --save-model model.joblib

Write-Host "Running forecast again by loading saved model..."
python forecast_tool.py --train-data sample_history.csv --future-data sample_future.csv --output predictions_loaded.csv --show-metrics --load-model model.joblib

Write-Host "Demo complete. Outputs saved to:"
Write-Host "  predictions.csv"
Write-Host "  predictions_loaded.csv"
