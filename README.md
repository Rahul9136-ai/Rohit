# Time Series Forecasting Tool for Chat Volume

This tool trains a machine learning model to forecast chat volume across multiple lines of business (LOBs). It supports 12 LOBs, future volume prediction, and accuracy evaluation when actual future data is available.

## Expected Data Format

### Training CSV (`--train-data`)
Required columns:
- `date` (YYYY-MM-DD)
- `lob` (line of business identifier)
- `number_orders` (numeric feature)
- `chat_volume` (target variable)

### Future CSV (`--future-data`, optional)
Required columns:
- `date`
- `lob`
- `number_orders`
Optional columns:
- `actual_chat` (previous or lag chat volume; if missing, the tool uses the last known history value)
- `chat_volume` (actual future volume for accuracy evaluation)

## Example Usage

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Use the provided sample data:

```bash
python forecast_tool.py --train-data sample_history.csv --future-data sample_future.csv --output predictions.csv --show-metrics
```

3. Save the trained model for reuse:

```bash
python forecast_tool.py --train-data sample_history.csv --future-data sample_future.csv --output predictions.csv --show-metrics --save-model model.joblib
```

4. Load the saved model later to skip retraining:

```bash
python forecast_tool.py --train-data sample_history.csv --future-data sample_future.csv --output predictions_loaded.csv --show-metrics --load-model model.joblib
```

5. If you do not have future data yet, use a horizon:

```bash
python forecast_tool.py --train-data sample_history.csv --horizon 30 --output predictions.csv
```

6. You can also inject your actual future chat volume in `sample_future.csv` by filling the `chat_volume` column. The tool will compute accuracy metrics when `--show-metrics` is enabled.

## Demo

There are two pre-built demo scripts:

- `run_demo.bat` — Windows batch script
- `run_demo.ps1` — PowerShell script

Run the PowerShell demo from the repository folder:

```powershell
.\run_demo.ps1
```

Run the batch-file demo:

```powershell
.\run_demo.bat
```

## Output
The tool generates `predictions.csv` containing:
- `date`
- `lob`
- `number_orders`
- `actual_chat`
- `predicted_chat`
- `chat_volume` (if future actuals were provided)

## Notes
- The model uses date-derived features plus `number_orders` and prior chat volume as predictors.
- If `--show-metrics` is enabled and actual future `chat_volume` is supplied, the tool prints MAE, RMSE, and MAPE.
- The tool can also save the trained model with `--save-model` for later reuse.
