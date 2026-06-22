"""Polynomial Regression model for predicting Pakistan petrol prices.

Fits a curved (polynomial) line that bends to match the accelerating rise in
prices. Change DEGREE to compare degree 2 vs 3. Run in Google Colab or locally.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

CSV_PATH = "/content/drive/MyDrive/petrol_prices_pakistan_2010_2025.csv"
TARGET_MONTH = 204  # month to predict (Month 1 = January 2010)
DEGREE = 3          # try 2 or 3


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    X = df[["Month"]]
    y = df["Petrol"]

    model = make_pipeline(PolynomialFeatures(DEGREE), LinearRegression())
    model.fit(X, y)

    r2 = model.score(X, y)
    future = pd.DataFrame({"Month": [TARGET_MONTH]})
    prediction = model.predict(future)[0]

    print(f"Degree {DEGREE} R\u00b2 (fit on known data): {r2:.4f}")
    print(f"Predicted petrol price at Month {TARGET_MONTH}: {prediction:.2f}")

    # Smooth curve for plotting.
    grid = pd.DataFrame({"Month": np.linspace(1, TARGET_MONTH, 300)})
    plt.scatter(X, y, s=10, label="Actual")
    plt.plot(grid, model.predict(grid), color="green", label=f"Degree {DEGREE} fit")
    plt.xlabel("Month")
    plt.ylabel("Petrol Price")
    plt.title(f"Polynomial Regression deg-{DEGREE} (R2 = {r2:.2f})")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
