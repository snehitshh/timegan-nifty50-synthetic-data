# compare_data.py
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def load_and_clean(path):
    df = pd.read_csv(path)
    df = df.dropna()
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df

real = load_and_clean("data/processed/nifty50_returns.csv")
synth = load_and_clean("data/processed/nifty50_synth_from_returns.csv")

print("Real shape:", real.shape)
print("Synth shape:", synth.shape)
print("Real dtypes:\n", real.dtypes)
print("Synth dtypes:\n", synth.dtypes)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.heatmap(real.select_dtypes("number").corr(), annot=True, cmap="coolwarm", center=0)
plt.title("Real Data Correlation")

plt.subplot(1, 2, 2)
sns.heatmap(synth.select_dtypes("number").corr(), annot=True, cmap="coolwarm", center=0)
plt.title("Synthetic Data Correlation")

plt.tight_layout()
plt.show()

print("✅ Comparison completed. Close the plot window to exit.")
plt.show(block=True)
input("Press Enter to exit...")
