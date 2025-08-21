# Financial & Portfolio Analytics Dashboard
# Tech Stack: Python, Streamlit, yfinance, Pandas, NumPy, Plotly, SQL (SQLite for simplicity)

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sqlite3

# ---------------------- DATABASE SETUP ----------------------
conn = sqlite3.connect('portfolio.db')
c = conn.cursor()
c.execute('''CREATE TABLE IF NOT EXISTS portfolios
             (id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT, weight REAL)''')
conn.commit()

# ---------------------- HELPER FUNCTIONS ----------------------

def download_data(tickers, start, end):
    data = yf.download(tickers, start=start, end=end, group_by="ticker", auto_adjust=True)
    
    # Handle multiple tickers (dict-like structure)
    if isinstance(data.columns, pd.MultiIndex):
        adj_close = data.xs("Close", level=1, axis=1)  # safer than 'Adj Close'
    else:
        # Single ticker
        adj_close = data[["Close"]] if "Close" in data.columns else data
    
    return adj_close.dropna()


def portfolio_metrics(returns, weights):
    port_return = np.sum(returns.mean() * weights) * 252
    port_volatility = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * 252, weights)))
    sharpe_ratio = port_return / port_volatility
    return port_return, port_volatility, sharpe_ratio

def monte_carlo_sim(returns, num_portfolios=5000):
    results = []
    tickers = returns.columns
    for _ in range(num_portfolios):
        weights = np.random.random(len(tickers))
        weights /= np.sum(weights)
        port_return, port_volatility, sharpe = portfolio_metrics(returns, weights)
        results.append([port_return, port_volatility, sharpe, weights])
    df = pd.DataFrame(results, columns=['Return', 'Volatility', 'Sharpe', 'Weights'])
    return df

# ---------------------- STREAMLIT APP ----------------------
st.set_page_config(page_title="Financial Analytics Dashboard", layout="wide")
st.title("📊 Financial & Portfolio Analytics Dashboard")

# Sidebar Inputs
st.sidebar.header("Portfolio Configuration")
tickers = st.sidebar.text_input("Enter tickers (comma separated)", "AAPL,MSFT,GOOGL,AMZN").split(",")
start = st.sidebar.date_input("Start Date", pd.to_datetime("2020-01-01"))
end = st.sidebar.date_input("End Date", pd.to_datetime("2023-01-01"))

# Download data
prices = download_data(tickers, start, end)
returns = prices.pct_change().dropna()

# Show raw data
st.subheader("Stock Price Data")
st.line_chart(prices)

# Correlation Heatmap
st.subheader("Correlation Heatmap")
corr = returns.corr()
fig_corr = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation Matrix")
st.plotly_chart(fig_corr, use_container_width=True)

# Portfolio Optimization
st.subheader("Portfolio Metrics & Monte Carlo Simulation")
mc_results = monte_carlo_sim(returns)
fig_mc = px.scatter(mc_results, x="Volatility", y="Return", color="Sharpe",
                    hover_data=['Weights'], title="Monte Carlo Simulation: Risk vs Return")
st.plotly_chart(fig_mc, use_container_width=True)

# Efficient Frontier (Best Sharpe)
best_portfolio = mc_results.iloc[mc_results['Sharpe'].idxmax()]
st.write("### Optimal Portfolio Weights:")
weights_table = pd.DataFrame(best_portfolio['Weights'], index=returns.columns, columns=['Weight'])
st.dataframe(weights_table)

# Pie chart of allocation
fig_pie = px.pie(weights_table, names=weights_table.index, values='Weight', title='Optimal Allocation')
st.plotly_chart(fig_pie)

# Portfolio Performance
port_return, port_vol, sharpe = portfolio_metrics(returns, best_portfolio['Weights'])
st.metric(label="Expected Annual Return", value=f"{port_return:.2%}")
st.metric(label="Annual Volatility", value=f"{port_vol:.2%}")
st.metric(label="Sharpe Ratio", value=f"{sharpe:.2f}")

# Save portfolio in DB
if st.sidebar.button("Save Portfolio"):
    c.execute("DELETE FROM portfolios")
    for ticker, weight in zip(returns.columns, best_portfolio['Weights']):
        c.execute("INSERT INTO portfolios (ticker, weight) VALUES (?, ?)", (ticker, float(weight)))
    conn.commit()
    st.sidebar.success("Portfolio saved to database!")

# Show saved portfolio
if st.sidebar.button("Load Saved Portfolio"):
    saved = pd.read_sql("SELECT * FROM portfolios", conn)
    st.sidebar.write(saved)
