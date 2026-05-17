import argparse
import os
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split


def ensure_columns(df, required, name):
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def create_date_features(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['weekday'] = df['date'].dt.weekday
    df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
    df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
    return df


def build_lag_feature(df):
    df = df.sort_values(['lob', 'date']).copy()
    df['actual_chat'] = df.groupby('lob')['chat_volume'].shift(1)
    df['actual_chat'] = df['actual_chat'].ffill().fillna(0).astype(float)
    return df


def prepare_training_data(df):
    ensure_columns(df, ['date', 'lob', 'number_orders', 'chat_volume'], 'Training data')
    df = create_date_features(df)
    df = build_lag_feature(df)
    x = pd.get_dummies(df[['lob', 'year', 'month', 'day', 'weekday', 'is_month_start', 'is_month_end', 'number_orders', 'actual_chat']], columns=['lob'])
    y = df['chat_volume']
    return x, y


def prepare_prediction_data(future_df, history_df, horizon=None):
    if future_df is None:
        return generate_future_grid(history_df, horizon)

    ensure_columns(future_df, ['date', 'lob', 'number_orders'], 'Future data')
    future = future_df.copy()
    future = create_date_features(future)

    if 'actual_chat' not in future.columns:
        last_chat = history_df.sort_values(['lob', 'date']).groupby('lob').tail(1)[['lob', 'chat_volume']]
        last_chat = last_chat.set_index('lob')['chat_volume'].to_dict()
        future['actual_chat'] = future['lob'].map(last_chat).fillna(0)
    else:
        future['actual_chat'] = future['actual_chat'].fillna(0)

    future['actual_chat'] = future['actual_chat'].astype(float)
    return future


def generate_future_grid(history_df, horizon):
    if horizon is None or horizon <= 0:
        raise ValueError('Please provide a positive --horizon when no future CSV is supplied.')

    history_df = create_date_features(history_df)
    last_date = history_df['date'].max()
    lobs = history_df['lob'].unique()
    future_rows = []

    order_means = history_df.groupby('lob')['number_orders'].mean().to_dict()
    recent_chat = history_df.sort_values(['lob', 'date']).groupby('lob').tail(1).set_index('lob')['chat_volume'].to_dict()

    for i in range(1, horizon + 1):
        row_date = last_date + timedelta(days=i)
        for lob in lobs:
            future_rows.append({
                'date': row_date,
                'lob': lob,
                'number_orders': order_means.get(lob, 0),
                'actual_chat': recent_chat.get(lob, 0),
            })

    future_df = pd.DataFrame(future_rows)
    future_df = create_date_features(future_df)
    future_df['actual_chat'] = future_df['actual_chat'].astype(float)
    return future_df


def train_model(x, y):
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(x, y)
    return model


def evaluate_predictions(actual, predicted):
    metrics = {
        'MAE': mean_absolute_error(actual, predicted),
        'RMSE': np.sqrt(mean_squared_error(actual, predicted)),
        'MAPE': mean_absolute_percentage_error(actual, predicted) if len(actual) > 0 else np.nan,
    }
    return metrics


def forecast(model, history_df, future_df):
    future = future_df.copy()
    future = future.sort_values(['lob', 'date']).reset_index(drop=True)
    predictions = []

    last_by_lob = history_df.sort_values(['lob', 'date']).groupby('lob').tail(1).set_index('lob')['chat_volume'].to_dict()

    for idx, row in future.iterrows():
        lob = row['lob']
        if idx == 0 or row['date'] != future.loc[idx - 1, 'date']:
            pass

        if np.isnan(row['actual_chat']) or row['actual_chat'] == 0:
            row_actual_chat = last_by_lob.get(lob, 0)
        else:
            row_actual_chat = row['actual_chat']

        feature = pd.DataFrame([{
            'lob': row['lob'],
            'year': row['year'],
            'month': row['month'],
            'day': row['day'],
            'weekday': row['weekday'],
            'is_month_start': row['is_month_start'],
            'is_month_end': row['is_month_end'],
            'number_orders': row['number_orders'],
            'actual_chat': row_actual_chat,
        }])
        feature = pd.get_dummies(feature, columns=['lob'])
        missing_cols = set(model.feature_names_in_) - set(feature.columns)
        for col in missing_cols:
            feature[col] = 0
        feature = feature[model.feature_names_in_]

        pred = model.predict(feature)[0]
        predictions.append(pred)
        last_by_lob[lob] = pred
        future.at[idx, 'actual_chat'] = pred

    future['predicted_chat'] = predictions
    return future


def split_train_test(x, y):
    return train_test_split(x, y, test_size=0.2, random_state=42)


def save_predictions(df, output_path):
    df.to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Forecast chat volume for multiple lines of business.')
    parser.add_argument('--train-data', required=True, help='CSV file with historical data: date,lob,number_orders,chat_volume')
    parser.add_argument('--future-data', help='Optional CSV file with future rows: date,lob,number_orders[,actual_chat][,chat_volume]')
    parser.add_argument('--horizon', type=int, default=14, help='Number of future days to forecast when no future data is supplied')
    parser.add_argument('--output', default='predictions.csv', help='CSV file for predicted results')
    parser.add_argument('--save-model', help='Path to save trained model as pickle file')
    parser.add_argument('--load-model', help='Path to load a pre-trained model instead of training a new one')
    parser.add_argument('--show-metrics', action='store_true', help='Compute accuracy metrics if future actual volume is available')
    args = parser.parse_args()

    history_df = pd.read_csv(args.train_data)
    x, y = prepare_training_data(history_df)

    x_train, x_test, y_train, y_test = split_train_test(x, y)

    if args.load_model:
        model = joblib.load(args.load_model)
        print(f'Loaded model from {args.load_model}')
    else:
        model = train_model(x_train, y_train)
        print('Trained a new model from historical data.')

    test_pred = model.predict(x_test)
    test_metrics = evaluate_predictions(y_test, test_pred)
    print('Training/test performance:')
    for key, value in test_metrics.items():
        print(f'  {key}: {value:.4f}')

    if args.save_model:
        joblib.dump(model, args.save_model)
        print(f'Saved model to {args.save_model}')

    future_df = pd.read_csv(args.future_data) if args.future_data else None
    future_data = prepare_prediction_data(future_df, history_df, args.horizon)
    forecast_df = forecast(model, history_df, future_data)
    save_predictions(forecast_df, args.output)

    if args.show_metrics:
        if 'chat_volume' in forecast_df.columns:
            metrics = evaluate_predictions(forecast_df['chat_volume'], forecast_df['predicted_chat'])
            print('Forecast accuracy on provided actuals:')
            for key, value in metrics.items():
                print(f'  {key}: {value:.4f}')
        else:
            print('No actual chat_volume column found in forecast output. Provide actuals in future data to compute accuracy.')


if __name__ == '__main__':
    main()
