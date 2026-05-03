import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

tickers = ['BTC-USD', 'NVDA', 'GLD', 'TLT']
prices = yf.download(tickers, start='2020-01-01', auto_adjust=True)['Close']
returns = prices.pct_change(fill_method=None).dropna()

num_portfolios = 5000
results = np.zeros((3, num_portfolios))
weights_record = []

mean_returns = returns.mean() * 252
cov_matrix = returns.cov() * 252
risk_free_rate = 0.04 


for i in range(num_portfolios):
    weights = np.random.random(len(tickers))
    weights /= np.sum(weights)
    weights_record.append(weights)


    p_ret = np.dot(weights, mean_returns)
    p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

    results[0,i] = p_ret
    results[1,i] = p_vol
    results[2,i] = (p_ret - risk_free_rate) / p_vol


max_sharpe_idx = np.argmax(results[2])
sdp, rp = results[1, max_sharpe_idx], results[0, max_sharpe_idx]
max_sharpe = results[2, max_sharpe_idx]
best_weights = weights_record[max_sharpe_idx]

plt.figure(figsize=(10, 7))
plt.scatter(results[1,:], results[0,:], c=results[2,:], cmap='viridis', marker='o', s=10, alpha=0.3)
plt.colorbar(label='Sharpe Ratio')
plt.scatter(sdp, rp, marker='*', color='r', s=200, label='Max Sharpe Ratio')
plt.title('Portfolio Optimization')
plt.xlabel('Volatility (Risk)')
plt.ylabel('Expected Returns')
plt.legend()
plt.show()

print("-" * 50)
print("THE PERFECT PORTFOLIO (Max Sharpe Ratio)")
print("-" * 50)
print(f"Expected Annual Return: {rp * 100:.2f}%")
print(f"Annual Volatility (Risk): {sdp * 100:.2f}%")
print(f"Sharpe Ratio: {max_sharpe:.2f}")
print("-" * 50)
print("OPTIMAL WEIGHTS:")
for ticker, weight in zip(tickers, best_weights):
    print(f"{ticker}: {weight * 100:.2f}%")
