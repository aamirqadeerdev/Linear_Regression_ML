"""Linear Regression model for predicting Pakistan petrol prices.

Fits a straight line to monthly petrol prices and predicts a future month.
Run in Google Colab or locally.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Path to the CSV (adjust if running locally).
CSV_PATH = "/content/drive/MyDrive/petrol_prices_pakistan_2010_2025.csv"
TARGET_MONTH = 204  # month to predict (Month 1 = January 2010)


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    X = df[["Month"]]
    y = df["Petrol"]

    model = LinearRegression()
    model.fit(X, y)

    r2 = model.score(X, y)
    future = pd.DataFrame({"Month": [TARGET_MONTH]})
    prediction = model.predict(future)[0]

    print(f"R\u00b2 (fit on known data): {r2:.4f}")
    print(f"Predicted petrol price at Month {TARGET_MONTH}: {prediction:.2f}")

    # Plot actual data and the fitted line.
    grid = pd.DataFrame({"Month": np.arange(1, TARGET_MONTH + 1)})
    plt.scatter(X, y, s=10, label="Actual")
    plt.plot(grid, model.predict(grid), color="red", label="Linear fit")
    plt.xlabel("Month")
    plt.ylabel("Petrol Price")
    plt.title(f"Linear Regression (R2 = {r2:.2f})")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
