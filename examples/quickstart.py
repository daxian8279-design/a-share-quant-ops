#!/usr/bin/env python3
"""快速验证：不需要 Tushare token，用合成数据跑通全链路。

    python examples/quickstart.py

它会做四件事：
  1. 造一段可复现的行情（固定随机种子）
  2. 用 rule 策略回测（含 A 股摩擦成本）
  3. 做样本内/样本外分割，验证不重叠
  4. 用 backtrader 跑一次完整回测

跑通了说明环境和依赖没问题，可以接真实数据了。
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import pandas as pd

import auto_trade as at
import common as cm
import strategies as st


def make_synthetic_bars(n=400, seed=42):
    """造一段可复现的日线数据（固定种子，每次跑结果一样）。"""
    rng = np.random.default_rng(seed)
    close = 10 * np.cumprod(1 + rng.normal(0.0006, 0.018, n))
    df = pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.003, n)),
            "high": close * (1 + np.abs(rng.normal(0, 0.008, n))),
            "low": close * (1 - np.abs(rng.normal(0, 0.008, n))),
            "close": close,
            "volume": rng.integers(5_000_000, 50_000_000, n),
        },
        index=pd.date_range("2025-01-01", periods=n, freq="B"),
    )
    # 框架需要的派生字段
    df["price_ma20"] = df["close"].rolling(20).mean()
    df["vol_ma20"] = df["volume"].rolling(20).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma20"].replace(0, float("nan"))
    df["pct_change"] = df["close"].pct_change() * 100
    return df.dropna()


def main():
    print("=" * 62)
    print("A 股量化运维实践 · 快速验证")
    print("=" * 62)

    df = make_synthetic_bars()
    print(f"\n[0] 合成数据：{len(df)} 根日线  {df.index[0].date()} → {df.index[-1].date()}")

    buy = lambda row, d, i: row["close"] > d.iloc[i]["price_ma20"]
    sell = lambda row, d, i: row["close"] < d.iloc[i]["price_ma20"]
    risk = dict(at.RISK_CONFIG)

    print("\n[1] 规则回测（含涨停不买、跌停不卖、滑点、T+1）")
    ret = at.run_rule_strategy(df, buy, sell, risk)
    print(f"    总收益：{ret:+.2f}%")

    print("\n[2] 样本内 / 样本外")
    strat = lambda d, r: at.run_rule_strategy(d, buy, sell, r)
    train_ret, test_ret = at.evaluate_strategy_out_of_sample(df, strat)
    print(f"    样本内：{train_ret:+.2f}%    样本外：{test_ret:+.2f}%")

    print("\n[3] 训练/测试分割是否重叠（必须为 0）")
    train_df, test_df, split, _ = cm.split_train_test(df)
    overlap = len(set(train_df.index) & set(test_df.index))
    print(f"    train {len(train_df)} / test {len(test_df)} / split {split} / 重叠 {overlap} 行")
    assert overlap == 0, "训练集与测试集重叠，存在样本泄露"
    print("    OK：无泄露")

    print("\n[4] backtrader 全链路（双均线）")
    train_m, test_m = cm.backtest_strategy_out_of_sample(df, st.DualMA)
    for label, m in (("样本内", train_m), ("样本外", test_m)):
        print(
            f"    {label}：收益 {m['return_pct']:+.2f}%  "
            f"回撤 {m['max_drawdown_pct']:.2f}%  "
            f"交易 {m['closed_trades']} 笔"
        )

    print("\n" + "=" * 62)
    print("全部跑通。接真实数据：在项目根目录建 .env 填 TUSHARE_TOKEN，")
    print("然后 from strategies import DualMA; backtest_strategy_out_of_sample(df, DualMA)")
    print("=" * 62)


if __name__ == "__main__":
    main()
