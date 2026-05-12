"""
Practical 9 - COVID-19 ML Model
Method: Linear Regression (OLS) + Time Series Forecasting
Dataset: https://www.kaggle.com/datasets/imdevskp/corona-virus-report
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import PolynomialFeatures
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. SAMPLE DATA (Replace with Kaggle CSV path)
# ─────────────────────────────────────────────
# To use real data, uncomment:
# df = pd.read_csv('country_wise_latest.csv')

# Sample data matching Kaggle's country_wise_latest.csv structure
data = {
    'Country/Region': ['USA','India','Brazil','Russia','France','Germany',
                       'UK','Italy','Spain','Mexico','Turkey','Colombia',
                       'Argentina','Iran','Poland'],
    'Confirmed':      [33614058,29823546,17883750,5285744,5717524,3727575,
                       4557991,4237790,3786706,2450094,5346385,3572010,
                       4191781,3094841,2884617],
    'Deaths':         [601038,383490,500079,128273,111069,91094,
                       128101,126767,80872,229626,48871,91379,
                       87063,83970,73787],
    'Recovered':      [25698116,28671409,16460987,4878029,355418,3454500,
                       13679,4060726,3026588,1886374,5179468,3411437,
                       3955143,2668648,2621073],
    'Active':         [7314904,768647,922684,279442,5251037,181981,
                       4416211,50297,679246,334094,117946,69194,
                       149575,342223,189757],
}

df = pd.DataFrame(data)
df['Mortality_Rate'] = (df['Deaths'] / df['Confirmed'] * 100).round(2)
df['Recovery_Rate']  = (df['Recovered'] / df['Confirmed'] * 100).round(2)

print("="*55)
print("  COVID-19 DATASET — SAMPLE (15 Countries)")
print("="*55)
print(df[['Country/Region','Confirmed','Deaths','Recovered']].to_string(index=False))


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
X = df[['Confirmed']].values          # Feature: Confirmed cases
y_deaths = df['Deaths'].values         # Target 1: Deaths
y_recovered = df['Recovered'].values   # Target 2: Recovered


# ─────────────────────────────────────────────
# 3. LINEAR REGRESSION — Deaths vs Confirmed
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_deaths, test_size=0.3, random_state=42)

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred = lr_model.predict(X_test)

r2   = r2_score(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\n" + "="*55)
print("  MODEL 1: Linear Regression (Deaths ~ Confirmed)")
print("="*55)
print(f"  Coefficient (slope) : {lr_model.coef_[0]:.6f}")
print(f"  Intercept           : {lr_model.intercept_:.2f}")
print(f"  R² Score            : {r2:.4f}")
print(f"  MAE                 : {mae:,.0f}")
print(f"  RMSE                : {rmse:,.0f}")


# ─────────────────────────────────────────────
# 4. POLYNOMIAL REGRESSION (Degree 2)
# ─────────────────────────────────────────────
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X_poly, y_deaths, test_size=0.3, random_state=42)

poly_model = LinearRegression()
poly_model.fit(X_train_p, y_train_p)
y_pred_p = poly_model.predict(X_test_p)

r2_poly = r2_score(y_test_p, y_pred_p)
print("\n" + "="*55)
print("  MODEL 2: Polynomial Regression (Degree=2)")
print("="*55)
print(f"  R² Score (poly)     : {r2_poly:.4f}")
print(f"  MAE                 : {mean_absolute_error(y_test_p, y_pred_p):,.0f}")
print(f"  RMSE                : {np.sqrt(mean_squared_error(y_test_p, y_pred_p)):,.0f}")


# ─────────────────────────────────────────────
# 5. TIME SERIES SIMULATION + FORECAST
# ─────────────────────────────────────────────
np.random.seed(42)
DAYS = 90
BASE_CASES  = 500000
BASE_DEATHS = 12000

days = np.arange(1, DAYS + 1)
cases  = np.cumsum(np.abs(np.random.normal(BASE_CASES / DAYS, 8000, DAYS)))
deaths = np.cumsum(np.abs(np.random.normal(BASE_DEATHS / DAYS, 400, DAYS)))

# Fit OLS on historical days
ts_model = LinearRegression()
ts_model.fit(days.reshape(-1,1), cases)
ts_deaths_model = LinearRegression()
ts_deaths_model.fit(days.reshape(-1,1), deaths)

# Forecast next 30 days
forecast_days  = np.arange(DAYS + 1, DAYS + 31).reshape(-1, 1)
forecast_cases  = ts_model.predict(forecast_days)
forecast_deaths = ts_deaths_model.predict(forecast_days)

ts_r2 = r2_score(cases, ts_model.predict(days.reshape(-1,1)))
print("\n" + "="*55)
print("  MODEL 3: Time Series — OLS Forecast (30 days)")
print("="*55)
print(f"  Slope (cases/day)   : {ts_model.coef_[0]:.1f}")
print(f"  R² Score            : {ts_r2:.4f}")
print(f"  Day 91 forecast     : {int(forecast_cases[0]):,} cases")
print(f"  Day 120 forecast    : {int(forecast_cases[-1]):,} cases")


# ─────────────────────────────────────────────
# 6. VISUALIZATIONS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('COVID-19 ML Analysis — Practical 9', fontsize=16, fontweight='bold', y=1.01)

# Plot 1: Bar chart top 10 countries
ax1 = axes[0, 0]
top10 = df.nlargest(10, 'Confirmed')
x_pos = np.arange(len(top10))
bars1 = ax1.bar(x_pos - 0.2, top10['Confirmed']/1e6, 0.4,
                label='Confirmed', color='#378add', alpha=0.85)
bars2 = ax1.bar(x_pos + 0.2, top10['Deaths']/1e6, 0.4,
                label='Deaths', color='#e24b4a', alpha=0.85)
ax1.set_xticks(x_pos)
ax1.set_xticklabels(top10['Country/Region'], rotation=45, ha='right', fontsize=8)
ax1.set_ylabel('Count (Millions)')
ax1.set_title('Top 10 Countries — Cases & Deaths')
ax1.legend(fontsize=9)
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.1f}M'))

# Plot 2: Linear Regression scatter
ax2 = axes[0, 1]
ax2.scatter(X/1e6, y_deaths/1e3, color='#378add', alpha=0.7, s=60, label='Actual data')
x_line = np.linspace(X.min(), X.max(), 200).reshape(-1,1)
ax2.plot(x_line/1e6, lr_model.predict(x_line)/1e3,
         color='#e24b4a', linewidth=2, label=f'LR fit (R²={r2:.3f})')
ax2.set_xlabel('Confirmed Cases (Millions)')
ax2.set_ylabel('Deaths (Thousands)')
ax2.set_title('Linear Regression: Deaths ~ Cases')
ax2.legend(fontsize=9)
ax2.annotate(f'y = {lr_model.coef_[0]:.4f}x + {lr_model.intercept_/1000:.1f}K',
             xy=(0.05, 0.9), xycoords='axes fraction', fontsize=9,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

# Plot 3: Time Series + Forecast
ax3 = axes[1, 0]
all_days = np.arange(1, DAYS + 31)
history_line = ts_model.predict(days.reshape(-1,1))
ax3.plot(days, cases/1000, color='#378add', linewidth=1.5, label='Historical cases', alpha=0.7)
ax3.plot(days, history_line/1000, color='#e24b4a', linewidth=2,
         linestyle='--', label=f'LR fit (R²={ts_r2:.3f})')
ax3.plot(forecast_days, forecast_cases/1000, color='#1d9e75', linewidth=2,
         linestyle='--', label='30-day forecast', marker='o', markersize=3)
ax3.axvline(x=DAYS, color='gray', linestyle=':', alpha=0.7, label='Forecast start')
ax3.fill_between(forecast_days.flatten(), forecast_cases/1000 * 0.9,
                  forecast_cases/1000 * 1.1, color='#1d9e75', alpha=0.15, label='±10% CI')
ax3.set_xlabel('Day')
ax3.set_ylabel('Cases (Thousands)')
ax3.set_title('Time Series + OLS Forecast (30 days)')
ax3.legend(fontsize=8)

# Plot 4: Model comparison bar (metrics)
ax4 = axes[1, 1]
models = ['Linear\nRegression', 'Polynomial\n(Deg 2)', 'Time Series\nOLS']
r2_scores = [r2, r2_poly, ts_r2]
colors = ['#378add', '#1d9e75', '#e24b4a']
bars = ax4.bar(models, r2_scores, color=colors, alpha=0.85, width=0.5)
ax4.set_ylim(0, 1.1)
ax4.set_ylabel('R² Score')
ax4.set_title('Model Comparison — R² Scores')
ax4.axhline(y=0.8, color='gray', linestyle='--', alpha=0.5, label='R²=0.8 threshold')
for bar, score in zip(bars, r2_scores):
    ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
             f'{score:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
ax4.legend(fontsize=9)

plt.tight_layout()
plt.savefig('covid_ml_output.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n  Plot saved as: covid_ml_output.png")
print("="*55)
