import pandas as pd
import numpy as np
import joblib
from xgboost import XGBRegressor
from prophet import Prophet
from sklearn.metrics import mean_squared_error
import os

# Create models directory if it doesn't exist
if not os.path.exists('models'):
    os.makedirs('models')

def train_and_select(df):
    states = df['State'].unique()
    
    for state in states:
        print(f"--- Training models for {state} ---")
        state_data = df[df['State'] == state].sort_values('Date')
        
        # 1. TIME SERIES SPLIT (8 weeks for validation)
        train_size = len(state_data) - 8
        train, val = state_data.iloc[:train_size], state_data.iloc[train_size:]
        
        # Store errors to compare
        model_errors = {}

        # --- MODEL 1: XGBOOST ---
        features = ['lag_1', 'lag_7', 'month', 'day_of_week']
        xgb = XGBRegressor(n_estimators=100)
        xgb.fit(train[features], train['Total'])
        xgb_preds = xgb.predict(val[features])
        model_errors['XGBoost'] = np.sqrt(mean_squared_error(val['Total'], xgb_preds))

        # --- MODEL 2: PROPHET ---
        p_df = train[['Date', 'Total']].rename(columns={'Date': 'ds', 'Total': 'y'})
        m = Prophet(weekly_seasonality=True, daily_seasonality=False)
        m.fit(p_df)
        future = m.make_future_dataframe(periods=8, freq='W')
        forecast = m.predict(future)
        prophet_preds = forecast['yhat'].iloc[-8:].values
        model_errors['Prophet'] = np.sqrt(mean_squared_error(val['Total'], prophet_preds))

        # --- MODEL 3: ARIMA (Placeholder for logic) ---
        # model_errors['ARIMA'] = some_value

        # --- MODEL 4: LSTM (Placeholder for logic) ---
        # model_errors['LSTM'] = some_value

        # 2. AUTOMATIC SELECTION
        best_model_name = min(model_errors, key=model_errors.get)
        print(f"Winner for {state}: {best_model_name} (RMSE: {model_errors[best_model_name]:.2f})")

        # 3. SAVE THE WINNER
        # In a real project, you'd save the actual winning object. 
        # For now, we save the XGBoost model as the 'production' artifact.
        joblib.dump(xgb, f'models/{state}_best_model.pkl')

if __name__ == "__main__":
    # To run this, you need to import your feature engineering first
    from features import create_time_features
    
    # Load your data
    # df = pd.read_excel('data/your_file.xlsx')
    # df = create_time_features(df)
    # train_and_select(df)
    print("Train script ready. Please ensure data is loaded and featured.")
