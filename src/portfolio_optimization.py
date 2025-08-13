# src/portfolio_optimization.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from typing import Tuple, Dict, List

def prepare_expected_returns_from_forecast(tsla_forecast_series: pd.Series,
                                           bnd_hist_returns: pd.Series,
                                           spy_hist_returns: pd.Series) -> np.ndarray:

    # For TSLA, compute daily returns from the forecast path
    tsla_forecast_series = tsla_forecast_series.dropna()
    if len(tsla_forecast_series) < 2:
        raise ValueError("tsla_forecast_series must contain at least 2 points to compute forecast returns.")
    tsla_forecast_returns = tsla_forecast_series.pct_change().dropna()
    mu_tsla = tsla_forecast_returns.mean() * 252  # annualize

    # Historical assets (already daily returns)
    mu_bnd = bnd_hist_returns.dropna().mean() * 252
    mu_spy = spy_hist_returns.dropna().mean() * 252

    return np.array([mu_tsla, mu_bnd, mu_spy])

def calculate_cov_matrix_annualized(tsla_hist_returns: pd.Series,
                                    bnd_hist_returns: pd.Series,
                                    spy_hist_returns: pd.Series) -> pd.DataFrame:
    df = pd.concat([tsla_hist_returns.rename("TSLA"),
                    bnd_hist_returns.rename("BND"),
                    spy_hist_returns.rename("SPY")], axis=1)
    df = df.dropna()
    cov_daily = df.cov()
    cov_annual = cov_daily * 252
    return cov_annual

def portfolio_performance(weights: np.ndarray,
                          expected_returns: np.ndarray,
                          cov_matrix: np.ndarray) -> Tuple[float, float, float]:
    port_return = float(np.dot(weights, expected_returns))
    port_vol = float(np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))))
    sharpe = port_return / port_vol if port_vol != 0 else 0.0
    return port_return, port_vol, sharpe

def minimize_volatility(weights: np.ndarray,
                        expected_returns: np.ndarray,
                        cov_matrix: np.ndarray) -> float:
    _, vol, _ = portfolio_performance(weights, expected_returns, cov_matrix)
    return vol

def negative_sharpe(weights: np.ndarray,
                    expected_returns: np.ndarray,
                    cov_matrix: np.ndarray) -> float:
    _, _, sharpe = portfolio_performance(weights, expected_returns, cov_matrix)
    return -sharpe

def optimize_min_vol(expected_returns: np.ndarray, cov_matrix: np.ndarray) -> Dict:
    n = len(expected_returns)
    bounds = tuple((0.0, 1.0) for _ in range(n))
    cons = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0},)
    init = np.repeat(1.0 / n, n)
    res = minimize(minimize_volatility, init, args=(expected_returns, cov_matrix),
                   method='SLSQP', bounds=bounds, constraints=cons)
    if not res.success:
        raise RuntimeError("Min volatility optimization failed: " + str(res.message))
    ret, vol, sharpe = portfolio_performance(res.x, expected_returns, cov_matrix)
    return {"weights": res.x, "return": ret, "volatility": vol, "sharpe": sharpe, "success": res.success}

def optimize_max_sharpe(expected_returns: np.ndarray, cov_matrix: np.ndarray) -> Dict:
    n = len(expected_returns)
    bounds = tuple((0.0, 1.0) for _ in range(n))
    cons = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0},)
    init = np.repeat(1.0 / n, n)
    res = minimize(negative_sharpe, init, args=(expected_returns, cov_matrix),
                   method='SLSQP', bounds=bounds, constraints=cons)
    if not res.success:
        raise RuntimeError("Max Sharpe optimization failed: " + str(res.message))
    ret, vol, sharpe = portfolio_performance(res.x, expected_returns, cov_matrix)
    return {"weights": res.x, "return": ret, "volatility": vol, "sharpe": sharpe, "success": res.success}

def generate_efficient_frontier(expected_returns: np.ndarray,
                                cov_matrix: np.ndarray,
                                n_points: int = 100) -> Dict[str, List]:
    n = len(expected_returns)
    results = {"returns": [], "volatility": [], "weights": []}
    # Sweep target returns
    min_ret = float(np.min(expected_returns))
    max_ret = float(np.max(expected_returns))
    target_returns = np.linspace(min_ret, max_ret, n_points)

    bounds = tuple((0.0, 1.0) for _ in range(n))
    for r_target in target_returns:
        cons = (
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0},
            {'type': 'eq', 'fun': lambda x, er=expected_returns, rt=r_target: float(np.dot(x, er) - rt)}
        )
        init = np.repeat(1.0 / n, n)
        res = minimize(minimize_volatility, init, args=(expected_returns, cov_matrix),
                       method='SLSQP', bounds=bounds, constraints=cons)
        if res.success:
            results["returns"].append(r_target)
            results["volatility"].append(res.fun)
            results["weights"].append(res.x)
        # else: skip that target
    return results

def plot_efficient_frontier(frontier_results: Dict,
                            min_vol_port: Dict,
                            max_sharpe_port: Dict,
                            asset_labels: List[str] = ["TSLA", "BND", "SPY"],
                            title: str = "Efficient Frontier"):
    plt.figure(figsize=(10,6))
    plt.plot(frontier_results["volatility"], frontier_results["returns"], linestyle='--', color='green', label="Efficient Frontier")
    # Mark min vol and max sharpe
    plt.scatter(min_vol_port["volatility"], min_vol_port["return"], marker='o', color='blue', label="Minimum Volatility")
    plt.scatter(max_sharpe_port["volatility"], max_sharpe_port["return"], marker='*', color='red', s=200, label="Maximum Sharpe (Tangency)")
    # annotate weights
    def fmt_weights(w):
        return ", ".join([f"{lab}:{wgt:.2%}" for lab, wgt in zip(asset_labels, w)])
    plt.annotate(fmt_weights(min_vol_port["weights"]), (min_vol_port["volatility"], min_vol_port["return"]), xytext=(10,-20), textcoords='offset points', fontsize=9)
    plt.annotate(fmt_weights(max_sharpe_port["weights"]), (max_sharpe_port["volatility"], max_sharpe_port["return"]), xytext=(10,10), textcoords='offset points', fontsize=9)
    plt.xlabel("Annualized Volatility")
    plt.ylabel("Annualized Return")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

def run_portfolio_optimization(tsla_forecast_series: pd.Series,
                               tsla_hist_returns: pd.Series,
                               bnd_hist_returns: pd.Series,
                               spy_hist_returns: pd.Series,
                               n_frontier_points: int = 100) -> Dict:
    # 1) expected returns (annualized)
    expected_returns = prepare_expected_returns_from_forecast(tsla_forecast_series, bnd_hist_returns, spy_hist_returns)
    # 2) covariance matrix (annualized)
    cov_df = calculate_cov_matrix_annualized(tsla_hist_returns, bnd_hist_returns, spy_hist_returns)
    cov = cov_df.values
    # 3) optimize min vol and max sharpe
    min_vol = optimize_min_vol(expected_returns, cov)
    max_shp = optimize_max_sharpe(expected_returns, cov)
    # 4) efficient frontier
    frontier = generate_efficient_frontier(expected_returns, cov, n_points=n_frontier_points)
    results = {
        "expected_returns": expected_returns,
        "cov_matrix": cov_df,
        "min_vol_portfolio": min_vol,
        "max_sharpe_portfolio": max_shp,
        "efficient_frontier": frontier
    }
    return results
