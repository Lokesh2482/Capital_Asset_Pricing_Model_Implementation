# 📊 Capital Asset Pricing Model (CAPM) Implementation

This repository (**Capital\_Asset\_Pricing\_Model\_Implementation**) contains a **professional CAPM analysis tool** implemented in Python.
It calculates **beta, alpha, expected returns, volatility, Sharpe ratio, regression confidence intervals, rolling betas, and Monte Carlo simulations**.
The implementation supports **multi-stock analysis**, comparison plots, and generates a **professional summary table** with export options (CSV/Markdown).

---

## ⚡ Features

* ✅ Download stock and market data automatically from **Yahoo Finance**
* ✅ Compute **monthly log returns** (default) or simple returns
* ✅ Fit CAPM regression → **Beta, Alpha, R², p-values**
* ✅ Calculate **expected annual return, volatility, Sharpe ratio**
* ✅ Confidence intervals for Beta and Alpha
* ✅ **Rolling Beta** visualization (time-varying systematic risk)
* ✅ **Monte Carlo simulations** for annual return distributions
* ✅ **Multi-stock CAPM comparison** regression plot
* ✅ **Cumulative returns plot** across stocks & market
* ✅ Professional **summary table** with interpretation of risk/return
* ✅ Export results as **CSV** or **Markdown**

---

## 📦 Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/yourusername/Capital_Asset_Pricing_Model_Implementation.git
cd Capital_Asset_Pricing_Model_Implementation
pip install -r requirements.txt
```

**requirements.txt**

```txt
numpy
pandas
matplotlib
scipy
yfinance
tabulate   # optional, for pretty summary tables
```

---

## 🚀 Usage

Run the analysis for your chosen stocks and market index:

```bash
python main.py
```

### Example (inside `main.py`)

```python
if __name__ == "__main__":
    stocks = ['IBM', 'AAPL']         # Stocks to analyze
    market_index = '^GSPC'           # Market benchmark (S&P 500)
    capm = CAPM(stocks, market_index, '2010-01-01', '2023-01-01')
    capm.analyze()
```

---

## 📊 Outputs

### 1. Regression Plot

Shows CAPM regression line with 95% confidence intervals.
*(Stock returns vs market returns)*

### 2. Rolling Beta

Visualizes how a stock’s **systematic risk (β)** changes over time.

### 3. Monte Carlo Simulation

Distribution of simulated annual returns based on historical volatility.

### 4. Multi-stock Comparison

CAPM regression fits for multiple stocks against the market.

### 5. Cumulative Returns

Shows cumulative growth of \$1 invested in each stock vs the market.

---

## 📑 Summary Table

At the end, a **professional CAPM summary table** is printed:

```text
=== CAPM Professional Summary Table ===

| Stock   |   Beta |   Alpha | Expected Return   |    R² |   Volatility |   Sharpe Ratio | Interpretation                                            |
|---------|--------|---------|-------------------|-------|--------------|----------------|----------------------------------------------------------|
| IBM     |  0.812 |  0.0032 |  7.45%            | 0.456 |        0.214 |          0.316 | Low beta → Less volatile than market. Moderate volatility|
| AAPL    |  1.210 | -0.0015 | 12.89%            | 0.623 |        0.312 |          0.559 | High beta → More volatile than market. Strong risk-adjust|
```

---

## 💾 Exporting Results

You can export the summary to CSV or Markdown:

```python
capm.export_summary_csv("capm_summary.csv")
capm.export_summary_markdown("capm_summary.md")
```

---

## 📚 Methodology

* **Returns**: Monthly log returns (`log(Pt / Pt-1)`)
* **CAPM Regression**:

  $$
  R_i - R_f = \alpha + \beta (R_m - R_f) + \epsilon
  $$
* **Expected Return**:

  $$
  E(R_i) = R_f + \beta \times (E(R_m) - R_f)
  $$
* **Risk Measures**:

  * Volatility → Std. deviation of monthly returns, annualized
  * Sharpe Ratio → $(E(R) - R_f) / \sigma$

---

## 📈 Example Run

```bash
python main.py
```

Output (terminal):

```
--- Professional CAPM Analysis for IBM ---
beta: 0.8123
alpha: 0.0032
expected_annual_return: 0.0745
r_squared: 0.4561
p_value: 0.0000
volatility: 0.2142
sharpe_ratio: 0.3157
Interpretation: Low beta → Less volatile than market. Moderate volatility. Positive risk-adjusted return.
```



