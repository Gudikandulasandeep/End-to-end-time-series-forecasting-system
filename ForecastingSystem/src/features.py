import pandas as pd

def create_time_features(df):
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['month'] = df['Date'].dt.month
    # Simple holiday flag (example: US holidays)
    df['is_holiday'] = df['Date'].dt.month.isin([12, 11, 7]).astype(int) 
    
    # Mandatory Lags & Rolling
    df['lag_1'] = df.groupby('State')['Total'].shift(1)
    df['lag_7'] = df.groupby('State')['Total'].shift(7)
    df['rolling_mean'] = df.groupby('State')['Total'].transform(lambda x: x.rolling(window=7).mean())
    return df.fillna(0)
