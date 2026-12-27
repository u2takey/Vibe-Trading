"""RSRS 择时（阻力支撑相对强度，光大证券 2017-05-01 技术择时系列报告之一）。

自然语言描述：用最近 18 日最高价对最低价的回归斜率刻画支撑/阻力相对
强度，斜率在过去 600 日中异常强（右偏标准分 > 0.7）时满仓，异常弱
（< -0.7）时空仓，中间区间保持原仓位。

精确规则（本实现口径，务必与报告披露一致）：
- 每日取最近 N=18 个交易日（含当日）的 (low, high) 做 OLS：
  high = alpha + beta * low + eps，beta 为当日 RSRS 斜率，
  R2 为该回归的决定系数；
- 标准分 z = (beta - beta 的最近 M=600 日均值) / 同期标准差
  （600 日窗口含当日，标准差用样本标准差 ddof=1）；
- 修正标准分 = z * R2（研报 §2.3：以拟合优度惩罚拟合差的标准分）；
- 右偏标准分 = 修正标准分 * beta = z * R2 * beta
  （研报 §2.3：将修正标准分与斜率相乘使分布右偏）；
- 状态机：右偏标准分 > S=0.7 → 目标仓位 1；< -0.7 → 0；
  其余（含指标未预热满的 NaN 期）保持上一仓位，初始仓位 0；
  只做多、二元仓位；
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，无未来函数。
  注意：A股 T+1、涨跌停、停牌、印花税均未模拟（见工具 README）。

参数出处与变体说明：
- 研报原文有四个版本：斜率版（N=18，beta>1 买、beta<0.8 卖）、
  标准分版（N=18, M=600, S=0.7）、修正标准分版（z*R2，N=18, M=600,
  S=0.7）、右偏标准分版（z*R2*beta，但研报改用 N=16, M=300, S=0.7）。
- 本实现取任务指定的标准参数 N=18, M=600, S=0.7 并叠加右偏修正
  （即右偏公式 + 标准分版参数），与研报右偏版的 N=16/M=300 不同，
  报告中必须披露这一差异，不得称作研报右偏版的原样复现。
- 研报另有价格优化版（买入信号再叠加 MA20 上行过滤），本实现未采用，
  是纯 RSRS 阈值状态机。
- 预热需求：beta 需 18 日，z 需其后 600 个 beta，合计约 617 个交易日；
  CLI 默认只多抓 400 个自然日，不够。回测须喂入足够长的历史
  （如 510300.SS 从 2012 年上市起喂入、2015-01-01 起算收益）。
"""
import numpy as np
import pandas as pd

N = 18        # OLS 回归窗口（交易日）
M = 600       # 标准分窗口（beta 个数，含当日）
S = 0.7       # 开/平仓阈值


def rsrs_score(df: pd.DataFrame, n: int = N, m: int = M) -> pd.Series:
    """右偏标准分序列 z * R2 * beta（预热不足处为 NaN）。"""
    x = df["low"].astype(float)
    y = df["high"].astype(float)
    sx = x.rolling(n).sum()
    sy = y.rolling(n).sum()
    sxx = (x * x).rolling(n).sum()
    syy = (y * y).rolling(n).sum()
    sxy = (x * y).rolling(n).sum()
    cov_num = n * sxy - sx * sy
    var_x = n * sxx - sx * sx
    var_y = n * syy - sy * sy
    beta = cov_num / var_x.where(var_x > 0)
    r2 = (cov_num * cov_num) / (var_x * var_y).where((var_x > 0) & (var_y > 0))
    z = (beta - beta.rolling(m).mean()) / beta.rolling(m).std()
    return z * r2 * beta


def generate_positions(df: pd.DataFrame) -> pd.Series:
    score = rsrs_score(df)
    pos = np.zeros(len(df))
    cur = 0.0
    for i, v in enumerate(score.to_numpy()):
        if np.isfinite(v):
            if v > S:
                cur = 1.0
            elif v < -S:
                cur = 0.0
        pos[i] = cur
    return pd.Series(pos, index=df.index)
