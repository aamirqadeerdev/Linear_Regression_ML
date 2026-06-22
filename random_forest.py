"""Random Forest model for predicting Pakistan petrol prices.

NOTE: Random Forest is a tree-based model and CANNOT extrapolate beyond the
range of the training data. For any month past the last one in the CSV, it
simply repeats the last known price (the forecast line goes flat). This script
demonstrates that limitation. Run in Google Colab or locally.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

CSV_PATH = "/content/drive/MyDrive/petrol_prices_pakistan_2010_2025.csv"
TARGET_MONTH = 204  # month to predict (Month 1 = January 2010)


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    X = df[["Month"]]
    y = df["Petrol"]

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X, y)

    r2 = model.score(X, y)
    future = pd.DataFrame({"Month": [TARGET_MONTH]})
    prediction = model.predict(future)[0]

    print(f"R\u00b2 (fit on known data): {r2:.4f}  <-- high, but only memorised history")
    print(f"Predicted petrol price at Month {TARGET_MONTH}: {prediction:.2f}")
    print(f"Last month in data: {df['Month'].max()} (so Month {TARGET_MONTH} is the future)")

    # Plot: note the flat line after the end of data.
    grid = pd.DataFrame({"Month": np.arange(1, TARGET_MONTH + 1)})
    plt.scatter(X, y, s=10, label="Actual")
    plt.plot(grid, model.predict(grid), color="purple", label="Random Forest")
    plt.axvline(df["Month"].max(), color="gray", linestyle="--", label="End of data")
    plt.xlabel("Month")
    plt.ylabel("Petrol Price")
    plt.title(f"Random Forest (R2 = {r2:.2f})")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
