# Practical 9 — COVID-19 Global Dashboard with ML

**Subject:** Machine Learning / Data Analytics Practical  
**Topic:** COVID-19 Global Dashboard  
**Dataset:** [Kaggle — Corona Virus Report](https://www.kaggle.com/datasets/imdevskp/corona-virus-report)  
**ML Methods:** Linear Regression, Polynomial Regression, Time Series Forecasting (OLS)

---

## 📁 Files

| File | Description |
|------|-------------|
| `covid_dashboard.html` | Frontend dashboard (open in any browser) |
| `covid_ml_model.py` | Python ML training script |
| `requirements.txt` | Python dependencies |

---

## 🚀 How to Run

### Frontend (No setup needed)
Just open `covid_dashboard.html` in any browser. No server required.

### Python ML Model
```bash
# Install dependencies
pip install -r requirements.txt

# Download dataset from Kaggle (optional — sample data is built-in)
# Place country_wise_latest.csv in the same folder

# Run the model
python covid_ml_model.py
```

---

## 🤖 ML Methods Used

### 1. Linear Regression (OLS)
Predicts **Deaths** from **Confirmed Cases**.

**Formula:**
```
ŷ = m·x + c

m = (n·Σxy − Σx·Σy) / (n·Σx² − (Σx)²)
c = (Σy − m·Σx) / n
```

### 2. Polynomial Regression (Degree 2)
Captures non-linear growth patterns in case data.

```
ŷ = a·x² + b·x + c
```

### 3. Time Series OLS Forecasting
Fits a linear trend to daily case data and forecasts future values.

---

## 📊 Evaluation Metrics

| Metric | Formula | Meaning |
|--------|---------|---------|
| R² Score | 1 − SS_res/SS_tot | Goodness of fit (1 = perfect) |
| MAE | Σ\|y − ŷ\| / n | Average absolute error |
| RMSE | √(Σ(y − ŷ)² / n) | Root mean squared error |

---

## 📈 Dashboard Features

- **Metric Cards** — Total cases, deaths, recovered, mortality rate
- **Bar Chart** — Top 10 countries by cases & deaths
- **Doughnut Chart** — Active / Recovered / Deaths distribution
- **Mortality Chart** — Horizontal bar chart per country
- **Scatter Plot** — Cases vs Recovered correlation
- **ML Forecast Chart** — Time series + OLS regression line + forecast
- **Data Table** — Full 15-country statistics with inline bars
- **Interactive Controls** — Select country & forecast horizon

---

## 📚 References

- Dataset: https://www.kaggle.com/datasets/imdevskp/corona-virus-report
- scikit-learn docs: https://scikit-learn.org
- Chart.js docs: https://www.chartjs.org
