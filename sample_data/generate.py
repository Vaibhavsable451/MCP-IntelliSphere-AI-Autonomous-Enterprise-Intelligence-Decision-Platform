import numpy as np, pandas as pd
rng = np.random.default_rng(7); n = 800
d = pd.DataFrame({
    "date": pd.date_range("2024-01-01", periods=n, freq="D").astype(str),
    "region": rng.choice(["North", "South", "East", "West"], n),
    "plan": rng.choice(["Basic", "Pro", "Enterprise"], n, p=[.5, .35, .15]),
    "tenure_months": rng.integers(1, 72, n),
    "monthly_spend": rng.normal(120, 40, n).round(2),
    "support_tickets": rng.poisson(2.2, n),
    "nps": rng.integers(0, 11, n)})
z = -1.2 + .35 * d.support_tickets - .03 * d.tenure_months - .12 * d.nps + .004 * d.monthly_spend + rng.normal(0, .6, n)
d["churned"] = np.where(1 / (1 + np.exp(-z)) > .5, "Yes", "No")
d["revenue"] = (d.monthly_spend * (1 + d.tenure_months / 40) + rng.normal(0, 15, n)).round(2)
d.to_csv("sample_data/enterprise_churn.csv", index=False)
