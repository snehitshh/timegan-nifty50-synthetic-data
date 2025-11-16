import yfinance as yf
import pandas as pd
import os

# --- Configuration ---
# Tickers for Nifty 50 and Bank Nifty
tickers = {
    "nifty_50": "^NSEI",
    "bank_nifty": "^NSEBANK"
}

# Data range
start_date = "2010-01-01"
end_date = "2025-11-04"

# Output directory (Corrected to your structure)
output_dir = "data/raw"
os.makedirs(output_dir, exist_ok=True)

# --- Download Function ---
def download_stock_data(ticker_symbol, file_name, start, end):
    print(f"Downloading {ticker_symbol} data...")
    try:
        # Download data from Yahoo Finance
        data = yf.download(ticker_symbol, start=start, end=end)
        
        if data.empty:
            print(f"No data found for {ticker_symbol} in the given range.")
            return

        # === THIS IS THE FIX ===
        # 1. Turn the 'Date' index into a 'Date' column
        data.reset_index(inplace=True)
        
        # 2. Select all the columns we need (including the new 'Date' column)
        final_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        data = data[final_columns]
        
        # 3. Save to CSV *without* the pandas index (0, 1, 2...)
        file_path = os.path.join(output_dir, file_name)
        data.to_csv(file_path, index=False) # Add index=False
        
        print(f"Successfully downloaded and saved data to: {file_path}")
        
    except Exception as e:
        print(f"Error downloading {ticker_symbol}: {e}")

# --- Execute Downloads ---
download_stock_data(
    ticker_symbol=tickers["nifty_50"],
    file_name="nifty_50_raw.csv",
    start=start_date,
    end=end_date
)

download_stock_data(
    ticker_symbol=tickers["bank_nifty"],
    file_name="bank_nifty_raw.csv",
    start=start_date,
    end=end_date
)