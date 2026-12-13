#!/usr/bin/env python3
"""经典技术指标策略集合（回测用）

这些策略都是公开的教科书方法（双均线、MACD、RSI、布林带、动量、突破、多均线），
放在这里的作用是**给回测框架提供可复现的基线**，不是可用的 alpha 来源。

真正的价值在配套的工程处理：涨跌停不可成交、滑点、T+1、样本内外分割、
以及外层的风控包装（见 common.py 的 wrap_strategy_with_risk）。

仅用于研究与教学，不构成投资建议。
"""

import sys

import backtrader as bt

from common import backtest_strategy_out_of_sample, fetch_daily_bars, get_tushare_pro, years_ago_ymd

# 注意：这里**不要**在模块顶层调用 get_tushare_pro()。
# 顶层副作用会让 `import strategies` 直接要求 TUSHARE_TOKEN，
# 别人 clone 下来想离线跑回测（用自带数据）会连 import 都失败。
# 需要联网取数时，在函数内部惰性获取。

# 风控参数（示例值，不是建议——请根据自己的资金规模和风险承受力重新设定）
# 每个字段的含义见 docs/03-a-share-pitfalls.md
RISK_CONFIG = {
    "max_position_pct": 0.2,      # 单票最大仓位占总资金比例
    "stop_loss_pct": -5.0,        # 止损线（负值）
    "take_profit_pct": 15.0,      # 止盈线
    "max_drawdown_pct": 12.0,     # 账户最大回撤，触及即停
    "daily_loss_limit_pct": 4.0,  # 单日亏损上限，触及当日不再开仓
}


class DualMA(bt.Strategy):
    params = (("fast", 5), ("slow", 20))

    def __init__(self):
        self.ma_fast = bt.indicators.SMA(self.data.close, period=self.params.fast)
        self.ma_slow = bt.indicators.SMA(self.data.close, period=self.params.slow)
        self.crossover = bt.indicators.CrossOver(self.ma_fast, self.ma_slow)

    def next(self):
        if not self.position and self.crossover > 0:
            self.buy()
        elif self.position and self.crossover < 0:
            self.close()


class MACDStrategy(bt.Strategy):
    def __init__(self):
        self.macd = bt.indicators.MACD(self.data.close)
        self.crossover = bt.indicators.CrossOver(self.macd.macd, self.macd.signal)

    def next(self):
        if not self.position and self.crossover > 0:
            self.buy()
        elif self.position and self.crossover < 0:
            self.close()


class RSIStrategy(bt.Strategy):
    params = (("period", 14), ("oversold", 30), ("overbought", 70))

    def __init__(self):
        self.rsi = bt.indicators.RSI(self.data.close, period=self.params.period)

    def next(self):
        if not self.position and self.rsi < self.params.oversold:
            self.buy()
        elif self.position and self.rsi > self.params.overbought:
            self.close()


class BollingerStrategy(bt.Strategy):
    params = (("period", 20), ("devfactor", 2.0))

    def __init__(self):
        self.boll = bt.indicators.BollingerBands(self.data.close, period=self.params.period, devfactor=self.params.devfactor)

    def next(self):
        if not self.position and self.data.close < self.boll.lines.bot:
            self.buy()
        elif self.position and self.data.close > self.boll.lines.top:
            self.close()


class MomentumStrategy(bt.Strategy):
    params = (("period", 3),)

    def __init__(self):
        self.momentum = bt.indicators.Momentum(self.data.close, period=self.params.period)

    def next(self):
        if not self.position and self.momentum > 0:
            self.buy()
        elif self.position and self.momentum < 0:
            self.close()


class BreakoutStrategy(bt.Strategy):
    params = (("period", 20),)

    def __init__(self):
        self.highest = bt.indicators.Highest(self.data.high, period=self.params.period)
        self.lowest = bt.indicators.Lowest(self.data.low, period=self.params.period)

    def next(self):
        if not self.position and self.data.close > self.highest[-1]:
            self.buy()
        elif self.position and self.data.close < self.lowest[-1]:
            self.close()


class MultiMA(bt.Strategy):
    params = (("ma1", 5), ("ma2", 10), ("ma3", 20))

    def __init__(self):
        self.ma1 = bt.indicators.SMA(self.data.close, period=self.params.ma1)
        self.ma2 = bt.indicators.SMA(self.data.close, period=self.params.ma2)
        self.ma3 = bt.indicators.SMA(self.data.close, period=self.params.ma3)

    def next(self):
        if not self.position and self.ma1 > self.ma2 > self.ma3:
            self.buy()
        elif self.position and self.ma1 < self.ma2 < self.ma3:
            self.close()


STRATEGIES = {
    "双均线": DualMA,
    "MACD": MACDStrategy,
    "RSI": RSIStrategy,
    "布林带": BollingerStrategy,
    "动量": MomentumStrategy,
    "突破": BreakoutStrategy,
    "多均线": MultiMA,
}


def get_data(stock_code, start_date=None, end_date=None):
    return fetch_daily_bars(get_tushare_pro(), stock_code, start_date or years_ago_ymd(1), end_date, min_rows=120)


def run_all_strategies(stock_code="600519.SH", initial_cash=100000):
    df = get_data(stock_code)
    if df is None or df.empty:
        raise RuntimeError("历史数据不足")
    print(f"\n📊 {stock_code} 多策略样本外回测")
    print(f"初始资金: {initial_cash}")
    print(f"风控: 单票{RISK_CONFIG['max_position_pct'] * 100:.0f}% 止损{RISK_CONFIG['stop_loss_pct']:.1f}% 回撤熔断{RISK_CONFIG['max_drawdown_pct']:.1f}%")
    print("-" * 118)
    print(f"{'策略':<10} {'训练收益':>10} {'验证收益':>10} {'验证回撤':>10} {'验证夏普':>10} {'验证胜率':>10}")
    results = []
    for name, strategy_class in STRATEGIES.items():
        train_metrics, test_metrics = backtest_strategy_out_of_sample(
            df,
            strategy_class,
            initial_cash=initial_cash,
            risk_config=RISK_CONFIG,
        )
        results.append((name, train_metrics, test_metrics))
        print(
            f"{name:<10} {train_metrics['return_pct']:>9.2f}% {test_metrics['return_pct']:>9.2f}% "
            f"{((test_metrics['max_drawdown_pct'] or 0)):>9.2f}% {((test_metrics['sharpe_ratio'] or 0)):>9.2f} {test_metrics['win_rate_pct']:>9.2f}%"
        )
    results.sort(key=lambda item: item[2]["return_pct"], reverse=True)
    print("-" * 118)
    print("🏆 验证期收益排名:")
    for i, (name, train_metrics, test_metrics) in enumerate(results, 1):
        print(
            f"  {i}. {name}: 训练 {train_metrics['return_pct']:+.2f}% | 验证 {test_metrics['return_pct']:+.2f}% | "
            f"回撤 {((test_metrics['max_drawdown_pct'] or 0)):.2f}% | 夏普 {((test_metrics['sharpe_ratio'] or 0)):.2f}"
        )
    return results


if __name__ == "__main__":
    # 示例代码，请替换成你要回测的股票
    stock = sys.argv[1] if len(sys.argv) > 1 else "600519.SH"
    run_all_strategies(stock)
