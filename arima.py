"""ARIMA model for predicting Pakistan petrol prices.

ARIMA (AutoRegressive Integrated Moving Average) is purpose-built for a single
time-series. Unlike tree models, it projects the trend forward into the future
and reports a confidence interval that widens with distance.

In Google Colab, statsmodels is pre-installed. If not, run: !pip install statsmodels
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

CSV_PATH = "/content/drive/MyDrive/petrol_prices_pakistan_2010_2025.csv"
TARGET_MONTH = 204    # month to predict (Month 1 = January 2010)
ORDER = (2, 1, 2)     # (p, d, q) - lowest AIC in testing


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    y = df["Petrol"].astype(float)
    n = len(y)

    model = ARIMA(y, order=ORDER).fit()
    print(model.summary())

    steps = TARGET_MONTH - n
    forecast = model.get_forecast(steps=steps)
    mean = forecast.predicted_mean
    ci = forecast.conf_int()  # 95% confidence interval

    print(f"\nPredicted petrol price at Month {TARGET_MONTH}: {mean.iloc[-1]:.2f}")
    print(f"95% range: {ci.iloc[-1, 0]:.2f} to {ci.iloc[-1, 1]:.2f}")

    # Plot actual + forecast + confidence band.
    future_x = np.arange(n + 1, TARGET_MONTH + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(np.arange(1, n + 1), y, label="Actual")
    plt.plot(future_x, mean, color="orange", label="ARIMA forecast")
    plt.fill_between(future_x, ci.iloc[:, 0], ci.iloc[:, 1],
                     color="moccasin", alpha=0.5, label="95% CI")
    plt.xlabel("Month")
    plt.ylabel("Petrol Price")
    plt.title(f"ARIMA {ORDER}")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
