

import numpy as np 
import matplotlib.pyplot as plt

from SFR_paths import kappa, theta, sigma, current_rate

n_paths = 5000
horizon_years = 1  
dt = 1 / 252
n_steps = int(horizon_years / dt)
seed = 42

decay = np.exp(-kappa * dt)
step_vol = sigma * np.sqrt((1 - np.exp(-2 * kappa * dt)) / (2 * kappa))

rng = np.random.default_rng(seed)
Z = rng.standard_normal(size=(n_steps, n_paths))

paths = np.empty((n_paths, n_steps + 1))
paths [:, 0] = current_rate

for t in range (n_steps):
    paths[:, t + 1] = (
        theta
        + (paths[:, t] - theta) * decay
        + step_vol * Z[t]
    )

T= horizon_years
analytic_mean = theta + (current_rate - theta) * np.exp(-kappa * T)
analytic_std = np.sqrt(sigma**2 / (2 * kappa) * (1 - np.exp(-2 * kappa * T)))

sim_mean = paths[:, -1].mean()
sim_std = paths[:, -1].std(ddof=1)
se_of_mean = analytic_std / np.sqrt(n_paths)

print(f"analytic mean at horizon:  {analytic_mean:.6f}")
print(f"simulated mean at horizon: {sim_mean:.6f}  (SE ≈ {se_of_mean:.6f})")
print(f"analytic std at horizon:   {analytic_std:.6f}")
print(f"simulated std at horizon:  {sim_std:.6f}")

terminal = paths[:, -1]
print(f"2.5th / 97.5th percentiles: {np.percentile(terminal, 2.5):.6f} / {np.percentile(terminal, 97.5):.6f}")
print(f"P(rate above today's): {np.mean(terminal > current_rate):.3f}")

# ----- fan chart -----
years = np.arange(n_steps + 1) * dt
pct = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)

plt.figure(figsize=(11, 6))
plt.fill_between(years, pct[0], pct[4], alpha=0.15, label="5-95% band")
plt.fill_between(years, pct[1], pct[3], alpha=0.25, label="25-75% band")
plt.plot(years, pct[2], color="black", label="median")
for i in range(20):
    plt.plot(years, paths[i], color="grey", alpha=0.25, linewidth=0.6)
plt.axhline(theta, color="green", linestyle=":", label="theta")
plt.axhline(current_rate, color="red", linestyle="--", label="today's rate")
plt.xlabel("years from today")
plt.ylabel("5Y par swap rate")
plt.legend()
plt.title("5000 simulated OU paths of the 5Y SFR")
plt.show()