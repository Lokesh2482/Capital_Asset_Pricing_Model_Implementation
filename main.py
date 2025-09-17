import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy import stats
from typing import List
import textwrap

# Optional: nicer terminal tables. If not installed, code still works.
try:
    from tabulate import tabulate
    HAS_TABULATE = True
except Exception:
    HAS_TABULATE = False

RISK_FREE_RATE = 0.05
MONTHS_IN_YEAR = 12

class CAPM:
    """
    Advanced CAPM Analysis with Professional Reporting:
    - Calculates beta, alpha, expected return, volatility, Sharpe ratio
    - Confidence intervals for regression
    - Rolling beta
    - Monte Carlo simulation of annual returns
    - Multi-stock CAPM comparison
    - Generates risk-return interpretation
    - Summary table of all metrics with pretty formatting + export helpers
    """
    def __init__(self, stocks: List[str], market: str, start_date: str, end_date: str):
        self.stocks = stocks
        self.market = market
        self.start_date = start_date
        self.end_date = end_date
        self.data = None
        self.summary = pd.DataFrame()

    def download_data(self) -> pd.DataFrame:
        tickers = self.stocks + [self.market]
        df = yf.download(tickers, self.start_date, self.end_date, auto_adjust=True)['Close']
        if isinstance(df, pd.Series):
            df = df.to_frame()
        df.dropna(inplace=True)
        return df

    def compute_returns(self, method='log') -> pd.DataFrame:
        prices = self.download_data()
        # Month-end resampling (month-end alias 'ME')
        prices = prices.resample('ME').last()
        returns = np.log(prices / prices.shift(1)) if method == 'log' else prices.pct_change()
        returns.dropna(inplace=True)
        return returns

    def fit_stock(self, stock: str, returns: pd.DataFrame) -> dict:
        X = returns[self.market].values
        Y = returns[stock].values

        beta, alpha, r_value, p_value, std_err = stats.linregress(X, Y)
        expected_return = RISK_FREE_RATE + beta * (returns[self.market].mean() * MONTHS_IN_YEAR - RISK_FREE_RATE)
        volatility = returns[stock].std() * np.sqrt(MONTHS_IN_YEAR)
        sharpe_ratio = (expected_return - RISK_FREE_RATE) / volatility

        # 95% confidence intervals
        n = len(X)
        t_val = stats.t.ppf(0.975, df=n-2)
        beta_ci = t_val * std_err
        residuals = Y - (alpha + beta * X)
        alpha_std = residuals.std() * np.sqrt(1/n + X.mean()**2 / np.sum((X - X.mean())**2))
        alpha_ci = t_val * alpha_std

        interpretation = self.interpret_risk(beta, volatility, sharpe_ratio)

        result = {
            'beta': beta,
            'alpha': alpha,
            'expected_annual_return': expected_return,
            'r_squared': r_value**2,
            'p_value': p_value,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'beta_ci': beta_ci,
            'alpha_ci': alpha_ci,
            'interpretation': interpretation
        }

        # Append to summary table
        self.summary.loc[stock] = {
            'Beta': beta,
            'Alpha': alpha,
            'Expected Return': expected_return,
            'R²': r_value**2,
            'Volatility': volatility,
            'Sharpe Ratio': sharpe_ratio,
            'Interpretation': interpretation
        }

        return result

    @staticmethod
    def interpret_risk(beta, volatility, sharpe):
        interpretation = ""
        if beta > 1:
            interpretation += "High beta → More volatile than market. "
        elif beta < 1:
            interpretation += "Low beta → Less volatile than market. "
        else:
            interpretation += "Beta ~ 1 → Market-like volatility. "

        if volatility > 0.25:
            interpretation += "High annualized volatility. "
        else:
            interpretation += "Moderate or low annualized volatility. "

        if sharpe > 1:
            interpretation += "Strong risk-adjusted return (Sharpe > 1)."
        elif sharpe > 0:
            interpretation += "Positive risk-adjusted return."
        else:
            interpretation += "Negative risk-adjusted return."
        return interpretation

    def plot_regression(self, stock: str, returns: pd.DataFrame, result: dict):
        X = returns[self.market]
        Y = returns[stock]
        beta = result['beta']
        alpha = result['alpha']
        beta_ci = result['beta_ci']
        alpha_ci = result['alpha_ci']

        plt.figure(figsize=(12,6))
        plt.scatter(X, Y, alpha=0.6, label=f'{stock} Returns')
        plt.plot(X, alpha + beta * X, color='red', label=f'CAPM Line: α={alpha:.4f}, β={beta:.2f}')
        plt.fill_between(X, (alpha - alpha_ci) + (beta - beta_ci)*X, (alpha + alpha_ci) + (beta + beta_ci)*X,
                         color='red', alpha=0.2, label='95% CI')
        plt.title(f'CAPM Regression for {stock}')
        plt.xlabel('Market Return')
        plt.ylabel(f'{stock} Return')
        plt.grid(True)
        plt.legend()
        plt.show()

    def rolling_beta(self, stock: str, returns: pd.DataFrame, window: int = 12):
        rolling_cov = returns[stock].rolling(window).cov(returns[self.market])
        rolling_var = returns[self.market].rolling(window).var()
        rolling_betas = rolling_cov / rolling_var

        plt.figure(figsize=(12,5))
        plt.plot(rolling_betas, label=f'{stock} Rolling Beta', color='purple')
        plt.axhline(1, color='red', linestyle='--', label='Beta = 1')
        plt.title(f'Rolling Beta ({window} months) for {stock}')
        plt.xlabel('Date')
        plt.ylabel('Beta')
        plt.grid(True)
        plt.legend()
        plt.show()

    def monte_carlo_returns(self, stock: str, returns: pd.DataFrame, simulations: int = 10000):
        mu = returns[stock].mean()
        sigma = returns[stock].std()
        sim_returns = np.random.normal(mu, sigma, simulations)
        annual_returns = ((1 + sim_returns) ** MONTHS_IN_YEAR) - 1

        plt.figure(figsize=(10,5))
        plt.hist(annual_returns, bins=50, edgecolor='black', alpha=0.7)
        plt.title(f'Monte Carlo Simulated Annual Returns for {stock}')
        plt.xlabel('Annual Return')
        plt.ylabel('Frequency')
        plt.grid(True)
        plt.show()

        print(f"Monte Carlo Expected Annual Return for {stock}: {annual_returns.mean():.4f}")

    def compare_stocks(self, returns: pd.DataFrame):
        plt.figure(figsize=(12,6))
        X = returns[self.market]

        # Plot regression + scatter for each stock separately
        for stock in self.stocks:
            beta, alpha, _, _, _ = stats.linregress(X, returns[stock].values)
            plt.scatter(X, returns[stock], alpha=0.4, label=f'{stock} Data')
            plt.plot(X, alpha + beta*X, linewidth=2, label=f'{stock} Fit (β={beta:.2f})')

        plt.title('CAPM Comparison of Stocks')
        plt.xlabel('Market Return')
        plt.ylabel('Stock Return')
        plt.legend()
        plt.grid(True)
        plt.show()

    def cumulative_returns_plot(self, returns: pd.DataFrame):
        cum_returns = (1 + returns).cumprod() - 1
        plt.figure(figsize=(12,6))
        for stock in self.stocks + [self.market]:
            plt.plot(cum_returns[stock], label=stock)
        plt.title('Cumulative Returns Comparison')
        plt.xlabel('Date')
        plt.ylabel('Cumulative Return')
        plt.legend()
        plt.grid(True)
        plt.show()

    # ---------------- formatting & export helpers ----------------
    def _format_summary_for_print(self, wrap_width: int = 60) -> pd.DataFrame:
        """Return a DataFrame with nicely formatted strings for terminal display."""
        if self.summary.empty:
            return self.summary.copy()

        df = self.summary.copy()

        # Ensure numeric columns exist
        for col in ['Beta','Alpha','Expected Return','R²','Volatility','Sharpe Ratio','Interpretation']:
            if col not in df.columns:
                df[col] = np.nan

        # Format numeric columns
        df['Beta'] = df['Beta'].apply(lambda x: f"{x:.4f}")
        df['Alpha'] = df['Alpha'].apply(lambda x: f"{x:.4f}")
        df['Expected Return'] = df['Expected Return'].apply(lambda x: f"{x*100:.2f}%" if pd.notnull(x) else "")
        df['R²'] = df['R²'].apply(lambda x: f"{x:.3f}")
        df['Volatility'] = df['Volatility'].apply(lambda x: f"{x:.3f}")
        df['Sharpe Ratio'] = df['Sharpe Ratio'].apply(lambda x: f"{x:.3f}")

        # Wrap interpretation text
        df['Interpretation'] = df['Interpretation'].fillna('').apply(lambda s: textwrap.fill(str(s), width=wrap_width))

        return df

    def print_summary(self, wrap_width: int = 60):
        """Print a pretty summary table to terminal. Uses tabulate if available."""
        if self.summary.empty:
            print("Summary is empty. Run analyze() first.")
            return

        df_print = self._format_summary_for_print(wrap_width).reset_index().rename(columns={'index': 'Stock'})

        if HAS_TABULATE:
            # tabulate handles DataFrame nicely
            print("\n=== CAPM Professional Summary Table ===\n")
            print(tabulate(df_print, headers='keys', tablefmt='github', showindex=False))
            print()
        else:
            # fallback: pandas to_string (aligned)
            print("\n=== CAPM Professional Summary Table ===\n")
            print(df_print.to_string(index=False))
            print()

    def export_summary_csv(self, filename: str = "capm_summary.csv"):
        """Save the raw numeric summary to CSV (not the pretty-formatted strings)."""
        if self.summary.empty:
            raise ValueError("Summary is empty. Run analyze() first.")
        self.summary.to_csv(filename)
        print(f"Saved summary CSV -> {filename}")

    def export_summary_markdown(self, filename: str = "capm_summary.md", wrap_width: int = 60):
        """Save a markdown (pretty) copy of the summary using formatted strings."""
        df_print = self._format_summary_for_print(wrap_width).reset_index().rename(columns={'index': 'Stock'})
        # Convert to markdown string using pandas (uses tabulate if available)
        try:
            md = df_print.to_markdown(index=False)
        except Exception:
            # safe fallback
            md = df_print.to_string(index=False)
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(md)
        print(f"Saved summary (pretty) -> {filename}")

    # -------------------------------------------------------------

    def analyze(self):
        returns = self.compute_returns()
        self.summary = pd.DataFrame(columns=['Beta','Alpha','Expected Return','R²','Volatility','Sharpe Ratio','Interpretation'])
        for stock in self.stocks:
            print(f"\n--- Professional CAPM Analysis for {stock} ---")
            result = self.fit_stock(stock, returns)
            for k, v in result.items():
                if k != 'interpretation':
                    print(f"{k}: {v:.4f}")
            print(f"Interpretation: {result['interpretation']}")
            self.plot_regression(stock, returns, result)
            self.rolling_beta(stock, returns)
            self.monte_carlo_returns(stock, returns)
        self.compare_stocks(returns)
        self.cumulative_returns_plot(returns)
        # Print nicely formatted summary
        self.print_summary()

if __name__ == "__main__":
    stocks = ['IBM', 'AAPL']
    market_index = '^GSPC'
    capm = CAPM(stocks, market_index, '2010-01-01', '2023-01-01')
    capm.analyze()
