import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configuration
STOCK_SYMBOL = "AAPL"
PERIOD = "2y"
TEST_SIZE = 0.2
LOOKBACK = 60

def fetch_stock_data(symbol, period):
    """Fetch historical stock data"""
    print(f"Fetching data for {symbol}...")
    data = yf.download(symbol, period=period, progress=False)
    return data

def create_features(data, lookback=LOOKBACK):
    """Create features from OHLCV data"""
    df = data.copy()
    
    # Technical indicators
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['RSI'] = calculate_rsi(df['Close'])
    df['MACD'] = calculate_macd(df['Close'])
    df['ATR'] = calculate_atr(df)
    
    # Price-based features
    df['Daily_Return'] = df['Close'].pct_change()
    df['Price_Range'] = (df['High'] - df['Low']) / df['Close']
    df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
    
    # Drop NaN values
    df = df.dropna()
    
    # Prepare X and y
    X, y = [], []
    for i in range(len(df) - lookback):
        X.append(df[['Open', 'High', 'Low', 'Close', 'Volume', 
                     'SMA_20', 'SMA_50', 'RSI', 'MACD', 'ATR', 
                     'Daily_Return', 'Price_Range', 'Volume_SMA']].iloc[i:i+lookback].values.flatten())
        y.append(df['Close'].iloc[i+lookback])
    
    return np.array(X), np.array(y), df

def calculate_rsi(prices, period=14):
    """Calculate Relative Strength Index"""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_macd(prices, fast=12, slow=26, signal=9):
    """Calculate MACD"""
    ema_fast = prices.ewm(span=fast).mean()
    ema_slow = prices.ewm(span=slow).mean()
    macd = ema_fast - ema_slow
    return macd

def calculate_atr(data, period=14):
    """Calculate Average True Range"""
    data['TR'] = np.maximum(
        data['High'] - data['Low'],
        np.maximum(
            abs(data['High'] - data['Close'].shift()),
            abs(data['Low'] - data['Close'].shift())
        )
    )
    return data['TR'].rolling(window=period).mean()

def train_models(X, y):
    """Train multiple models"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=42
    )
    
    # Normalize features
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {}
    
    # Linear Regression
    print("Training Linear Regression...")
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    models['Linear Regression'] = (lr, X_test_scaled, y_test)
    
    # Random Forest
    print("Training Random Forest...")
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)
    models['Random Forest'] = (rf, X_test_scaled, y_test)
    
    return models, scaler

def evaluate_models(models):
    """Evaluate and compare models"""
    results = {}
    
    for name, (model, X_test, y_test) in models.items():
        y_pred = model.predict(X_test)
        
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'predictions': y_pred,
            'actual': y_test
        }
        
        print(f"\n{name}:")
        print(f"  RMSE: ${rmse:.2f}")
        print(f"  MAE:  ${mae:.2f}")
        print(f"  R²:   {r2:.4f}")
    
    return results

def plot_results(results, stock_symbol):
    """Plot actual vs predicted prices"""
    fig, axes = plt.subplots(1, len(results), figsize=(14, 5))
    
    if len(results) == 1:
        axes = [axes]
    
    for ax, (name, metrics) in zip(axes, results.items()):
        ax.plot(metrics['actual'], label='Actual', linewidth=2)
        ax.plot(metrics['predictions'], label='Predicted', linewidth=2, alpha=0.7)
        ax.set_title(f"{name}\nR² Score: {metrics['R2']:.4f}")
        ax.set_xlabel('Time Steps')
        ax.set_ylabel('Price ($)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{stock_symbol}_prediction.png', dpi=100)
    print(f"\nPlot saved as {stock_symbol}_prediction.png")
    plt.show()

def main():
    print("=" * 60)
    print("Stock Market Price Prediction using Machine Learning")
    print("=" * 60)
    
    # Fetch data
    data = fetch_stock_data(STOCK_SYMBOL, PERIOD)
    print(f"Data shape: {data.shape}")
    
    # Create features
    X, y, df = create_features(data, LOOKBACK)
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Train models
    models, scaler = train_models(X, y)
    
    # Evaluate models
    results = evaluate_models(models)
    
    # Plot results
    plot_results(results, STOCK_SYMBOL)
    
    print("\n" + "=" * 60)
    print("Prediction complete!")

if __name__ == "__main__":
    main()
