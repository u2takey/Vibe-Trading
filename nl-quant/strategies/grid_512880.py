"""网格交易（5% 固定网格、半仓起步）——证券ETF 512880.SS。

网友推荐组合：网格交易 × 证券ETF 512880.SS。设计与本站已发布的
中证500ETF（510500.SS）网格报告完全相同（5% 固定网格、半仓起步、
每格调仓 5 个百分点、锚点固定不移动），仅标的与锚点日不同，
以保证跨标的可比性。
该 ETF 于 2016-07-26 上市，回测起始日取 2016-08-01；Yahoo 早期
数据稀疏（上市初期仅 07-26、07-29 两行且成交量为 0），起始日后
首个交易日为 2016-08-05，锚点价取该日复权收盘价。

来源（公开中文博客，2026-12-27 查阅）：
- 犀牛的博客《量化 | 网格交易》（2020-05-17）
  http://benpaodewoniu.github.io/2020/05/17/quantify2/
  该文整理并引用知乎问题「不知道哪位交易员可以解释下网格交易法？」
  https://www.zhihu.com/question/39851961/answer/86308750
- 原作者声称（转述，非本站验证）：先投入一半资金，画好 5% 固定网格，
  把持股分为 10 份，每上涨 5% 卖出 1 份、每下跌 5% 买入 1 份；
  若 1 个月有 10 次对冲，按其算法月盈利约 2%、年收益在 25% 以上；
  即使每月只对冲 2 次，结果也不比银行差。文中另引香农半仓再平衡
  「每年复利 29%」的说法（历史传闻，未经本站核实）。

精确规则（本文件实现）：
- 锚点价 = 回测起始日 2016-08-01 当日或其后第一个交易日
  （2016-08-05，Yahoo 数据中起始日后首个交易日）的复权收盘价；起始目标仓位 50%（半仓起步）。
- 网格档位 k = floor(ln(当日复权收盘价 / 锚点价) / ln(1.05))，
  即价格每高出锚点一个 5% 等比格，k 加 1；每低一个格，k 减 1。
- 目标仓位 = clip(0.50 - 0.05 * k, 0, 1)：每涨一格减仓 5 个百分点
  （对应卖出初始持股的 1/10），每跌一格加仓 5 个百分点
  （对应动用初始现金的 1/10）；涨满 10 格清仓、跌满 10 格满仓，
  超出网格范围后仓位钉在 0 / 1，不再交易（「破网」）。
- 只做多；锚点固定不移动（固定网格，不随价格漂移重置）。

假设与近似（重要）：
- 经典网格靠盘中挂单在网格价成交，本实现用日线收盘价近似：
  t 日收盘价落入哪一格，就在 t 日收盘决定目标仓位，引擎让其赚
  t+1 日收益。盘中触格又收回的往返一律抓不到，跳空跨多格则
  一次调多档；与真实网格的成交次数/价格都有差异。
- 原规则是「等份数」买卖（每格固定份额），引擎只能表达目标仓位
  权重，故用「每格调仓 5 个百分点」近似；净值变化后每格金额
  随之缩放，与固定份额网格不完全等价。
- 用复权价定格（分红再投入口径），实盘网格按交易价定格，
  除息日会有小偏差。
- T+1、涨跌停、停牌、印花税未模拟（ETF 本身免印花税）；
  成本按全站分档（A股总 0.08%/换手）按仓位变化幅度由引擎收取，
  空仓现金按 2%/年计息。
"""
import numpy as np
import pandas as pd

ANCHOR_DATE = "2016-08-01"  # 回测起始日，锚点取当日或其后第一个交易日
STEP = 0.05                  # 网格间距 5%
BASE_WEIGHT = 0.50           # 半仓起步
TRANCHE = 0.05               # 每格调仓 5 个百分点（初始持股/现金的 1/10）


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    anchor_idx = df.index.searchsorted(pd.Timestamp(ANCHOR_DATE))
    if anchor_idx >= len(df):
        return pd.Series(BASE_WEIGHT, index=df.index)
    anchor = float(price.iloc[anchor_idx])

    ratio = (price / anchor).to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.floor(np.log(ratio) / np.log(1.0 + STEP))
    k = np.nan_to_num(k, nan=0.0, posinf=10.0, neginf=-10.0)
    pos = np.clip(BASE_WEIGHT - TRANCHE * k, 0.0, 1.0)
    pos[:anchor_idx] = BASE_WEIGHT  # 锚点前（预热期）保持半仓，不参与回测区间
    return pd.Series(pos, index=df.index)
