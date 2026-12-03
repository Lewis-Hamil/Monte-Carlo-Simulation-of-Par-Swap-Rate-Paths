# simulating SFR paths via a monte carlo

import pandas as pd
import numpy as np

data = pd.read_excel(
    'D:/swaps with assumed IR data/synthetic_swap_rate_inputs.xlsx',
    sheet_name='Synthetic swap data',
    skiprows=13,
    usecols=['Date', 'SFR_5Y']
)
rates = data['SFR_5Y']

# match each day's rate with the following day's rate
pairs = pd.DataFrame({
    'today': rates,
    'tomorrow': rates.shift(-1)
}).dropna()

# AR(1) fit: tomorrow = a + b*today
b, a = np.polyfit(pairs['today'], pairs['tomorrow'], deg=1)

# OU parameters
dt = 1 / 252
kappa = -np.log(b) / dt
theta = a / (1 - b)
half_life = np.log(2) / kappa

# shock size from residuals
residuals = pairs["tomorrow"] - (a + b * pairs["today"])
resid_std = residuals.std(ddof=2)
sigma = resid_std * np.sqrt(2 * kappa / (1 - b**2))

# starting point for the simulation
current_rate = pairs["today"].iloc[-1]


# ---------- display code: only runs when you run this file directly ----------
if __name__ == "__main__":
    print(pairs.head())
    print('a = ', a)
    print('b = ', b)
    print('kappa = ', kappa)
    print('theta = ', theta)
    print('half-life = ', half_life)
    print("daily residual std =", resid_std)
    print("sigma =", sigma)
    print("sigma (basis points per sqrt-year) =", sigma * 10000)

    # one simulated step
    z = np.random.normal()
    next_rate = (
        theta
        + (current_rate - theta) * np.exp(-kappa * dt)
        + sigma * np.sqrt((1 - np.exp(-2 * kappa * dt)) / (2 * kappa)) * z
    )
    print("current rate =", current_rate)
    print("next rate =", next_rate)

    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left plot: today vs tomorrow
    ax1.scatter(pairs["today"], pairs["tomorrow"], s=5, alpha=0.5, label="data")

    x = np.linspace(pairs["today"].min(), pairs["today"].max(), 100)
    ax1.plot(x, a + b * x, color="red", label="fitted line")
    ax1.plot(x, x, color="black", linestyle="--", label="tomorrow = today")
    ax1.axvline(theta, color="green", linestyle=":", label="theta")

    ax1.set_xlabel("today's 5Y rate")
    ax1.set_ylabel("tomorrow's 5Y rate")
    ax1.legend()

    # Right plot: the rate over time
    ax2.plot(rates.values)
    ax2.axhline(theta, color="green", linestyle=":", label="theta")
    ax2.set_xlabel("day")
    ax2.set_ylabel("5Y rate")
    ax2.legend()

    plt.tight_layout()
    plt.show()