
import pandas as pd
import numpy as np
import os

np.random.seed(6)

os.makedirs("data/clean", exist_ok=True)

dates = pd.date_range(end="2026-12-06", periods=120)

rows = []

for date in dates:
    for i in range(np.random.randint(5, 16)):
        rows.append({
            "date": date,
            "status": np.random.choice(
                ["paid", "cancelled"],
                p=[0.85, 0.15]
            ),
            "price": np.random.randint(500, 10000),
            "quantity": np.random.randint(1, 5)
        })

df = pd.DataFrame(rows)
df.to_csv("data/clean/sales.csv", index=False)

print("Создано строк:", len(df))
print("Файл sales.csv успешно заполнен!")
