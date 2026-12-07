
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# Загружаем данные
s = pd.read_csv("data/clean/sales.csv")

# Проверяем необходимые столбцы
required = ["date", "status", "price", "quantity"]

for col in required:
    if col not in s.columns:
        raise ValueError(f"Нет столбца: {col}")

# Оставляем оплаченные продажи
s["date"] = pd.to_datetime(s["date"], errors="coerce")
s["price"] = pd.to_numeric(s["price"], errors="coerce")
s["quantity"] = pd.to_numeric(s["quantity"], errors="coerce")

s = s.dropna(subset=["date", "price", "quantity"])
s = s.loc[s["status"].eq("paid")].copy()

s["revenue"] = s["price"] * s["quantity"]

# Суммируем продажи по дням
daily = s.groupby(
    s["date"].dt.normalize()
)["revenue"].sum()

# Проверяем период и заполняем пропущенные дни
daily = daily.asfreq("D", fill_value=0)

if len(daily) < 44:
    raise ValueError("Недостаточно данных для теста и окна 14 дней")

# Базовая модель: продажи 7 дней назад
baseline = daily.shift(7)

# Скользящие средние
rolling7 = daily.shift(1).rolling(7).mean()
rolling14 = daily.shift(1).rolling(14).mean()

# Последние 30 дней — тест
test = daily.iloc[-30:]

results = pd.DataFrame({
    "date": test.index,
    "fact": test.values,
    "baseline_7": baseline.iloc[-30:].values,
    "rolling_7": rolling7.iloc[-30:].values,
    "rolling_14": rolling14.iloc[-30:].values
})

# Проверяем прогнозы
if results.isna().any().any():
    raise ValueError("В прогнозах обнаружены NaN")

# Считаем ошибки
results["error_baseline"] = abs(
    results["fact"] - results["baseline_7"]
)

results["error_rolling7"] = abs(
    results["fact"] - results["rolling_7"]
)

results["error_rolling14"] = abs(
    results["fact"] - results["rolling_14"]
)

# MAE
mae_baseline = results["error_baseline"].mean()
mae_7 = results["error_rolling7"].mean()
mae_14 = results["error_rolling14"].mean()

print("MAE базовой модели:", round(mae_baseline, 2))
print("MAE скользящей модели 7 дней:", round(mae_7, 2))
print("MAE скользящей модели 14 дней:", round(mae_14, 2))

# Выбираем лучшую модель
scores = {
    "baseline_7": mae_baseline,
    "rolling_7": mae_7,
    "rolling_14": mae_14
}

best_model = min(scores, key=scores.get)

# Прогноз на следующий день
if best_model == "baseline_7":
    next_prediction = daily.iloc[-7]
elif best_model == "rolling_7":
    next_prediction = daily.tail(7).mean()
else:
    next_prediction = daily.tail(14).mean()

print("\nЛучшая модель:", best_model)
print("Прогноз на следующий день:", round(next_prediction, 2))

# Сохраняем таблицу
os.makedirs("reports", exist_ok=True)

results.to_csv(
    "reports/forecast_test.csv",
    index=False
)

# График
plt.figure(figsize=(13, 6))

plt.plot(results["date"], results["fact"],
         label="Фактические продажи")

plt.plot(results["date"], results["baseline_7"],
         label="Базовая модель")

plt.plot(results["date"], results["rolling_7"],
         label="Среднее 7 дней")

plt.plot(results["date"], results["rolling_14"],
         label="Среднее 14 дней")

plt.title("Прогнозирование продаж за последние 30 дней")
plt.xlabel("Дата")
plt.ylabel("Выручка")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("reports/forecast.png")
plt.show()

print("\nФайлы сохранены в папке reports")
