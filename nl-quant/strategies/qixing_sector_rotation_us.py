"""七星高照核心简化·美股行业 ETF 轮动。

来源：聚宽社区「七星高照」ETF 轮动（39 只 ETF、七层过滤），公开
拆解 https://www.agents-quant.com/blog/qixing-etf-rotation-local-backtest/
与同类「五福闹新春」https://www.airyv.com/p/wufu-etf-momentum-rotation-backtest/
适配/简化差异（重要）：只复现动量打分核心——最近 25 日加权对数
回归斜率 × R²，score = (exp(slope*250)-1) * R²；省略原版七层过滤、
震荡期处理与分钟级止损；池子由 A股 ETF 换为 9 只美股行业 ETF
（XLK/XLF/XLE/XLV/XLI/XLY/XLP/XLU/XLB）。属简化适配，不是原版复现；
公开拆解已指出原版参数有过拟合风险。

规则：每日打分，全仓持有得分最高且为正者，否则空仓计息。加权回归
权重随时间线性递增（1..25，越近权重越大），x = 0..24。
"""
import numpy as np
import pandas as pd

SYMBOLS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]
BENCHMARK = "SPY"
WINDOW = 25


def momentum_score(prices: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """score = (exp(slope*250)-1) * R^2 from weighted log-price regression
    over the last `window` days (weights 1..window, recent heavier)."""
    x = np.arange(window, dtype=float)
    w = np.arange(1, window + 1, dtype=float)
    sw = w.sum()
    x_bar = (w * x).sum() / sw
    dx = x - x_bar
    var_x = (w * dx ** 2).sum()
    logp = np.log(prices.to_numpy(dtype=float))
    n, k = logp.shape
    scores = np.full((n, k), np.nan)
    if n >= window:
        # Strided windows: (n-window+1, k, window)
        win = np.lib.stride_tricks.sliding_window_view(logp, window, axis=0)
        valid = ~np.isnan(win).any(axis=2)
        y = np.nan_to_num(win)
        y_bar = (y * w).sum(axis=2) / sw
        dy = y - y_bar[:, :, None]
        cov = (dy * (w * dx)).sum(axis=2)
        var_y = (dy ** 2 * w).sum(axis=2)
        slope = cov / var_x
        r2 = np.where(var_y > 0, cov ** 2 / (var_x * np.maximum(var_y, 1e-300)), 0.0)
        s = (np.exp(slope * 250) - 1) * r2
        scores[window - 1:] = np.where(valid, s, np.nan)
    return pd.DataFrame(scores, index=prices.index, columns=prices.columns)


def generate_weights(prices: pd.DataFrame) -> pd.DataFrame:
    pool = prices[SYMBOLS]
    score = momentum_score(pool)
    w = pd.DataFrame(0.0, index=pool.index, columns=pool.columns)
    arr = w.to_numpy()
    vals = score.to_numpy()
    best = np.nanargmax(np.where(np.isnan(vals), -np.inf, vals), axis=1)
    best_val = vals[np.arange(len(vals)), best]
    rows = np.where(~np.isnan(best_val) & (best_val > 0))[0]
    arr[rows, best[rows]] = 1.0
    return pd.DataFrame(arr, index=pool.index, columns=pool.columns)
