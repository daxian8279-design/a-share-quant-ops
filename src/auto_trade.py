#!/usr/bin/env python3
"""模拟撮合执行器（paper trading）

按 RISK_CONFIG 里的规则，在日线数据上模拟买卖：
涨跌停不可成交、滑点计入成本、熊市禁开新仓。

**这里没有任何真实券商接口。** 想接实盘请自己实现，并自行承担合规与资金风险。

仅用于研究与教学，不构成投资建议。
"""

import logging
import json
from pathlib import Path

from common import fetch_daily_bars, get_tushare_pro, today_ymd, years_ago_ymd

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
CANDIDATE_POOL_FILE = BASE_DIR / "candidate_pool.json"
# 模拟盘初始资金（示例值）
INITIAL_CASH = 100000

# 风控与 A 股规则（示例值，请自行调整）
RISK_CONFIG = {
    # --- 仓位与止损 ---
    "max_position_pct": 0.2,          # 单票最大仓位比例
    "stop_loss_pct": -8.0,            # 止损线（负值）
    "take_profit_pct": None,          # 止盈线，None = 不设
    "max_drawdown_pct": 12.0,         # 账户最大回撤
    "daily_loss_limit_pct": 4.0,      # 单日亏损上限

    # --- 摩擦成本（回测和实盘对不上的头号原因）---
    "buy_slippage_pct": 0.2,          # 买入滑点
    "sell_slippage_pct": 0.2,         # 卖出滑点

    # --- A 股特殊规则 ---
    "block_buy_on_limit_up": True,    # 涨停不买（买不进，挂单可能不成交）
    "block_sell_on_limit_down": True, # 跌停不卖（卖不掉）
    "limit_move_pct": 9.8,            # 涨跌停判定阈值（留出四舍五入余量）
    "disable_buys_in_bear_market": True,  # 熊市不开新仓
    "benchmark_ma_short": 20,         # 熊市判定：短均线（与 common.py 统一命名）
    "benchmark_ma_long": 60,          # 熊市判定：长均线（与 common.py 统一命名）
}

_pro = None


def daily_pct_change(df, i):
    if i <= 0:
        return 0
    prev_close = df.iloc[i - 1]["close"]
    if not prev_close:
        return 0
    return (df.iloc[i]["close"] - prev_close) / prev_close * 100


def is_limit_up(df, i, risk):
    return daily_pct_change(df, i) >= risk["limit_move_pct"]


def is_limit_down(df, i, risk):
    return daily_pct_change(df, i) <= -risk["limit_move_pct"]


def in_bear_market(df, i, risk):
    short_period = risk["benchmark_ma_short"]
    long_period = risk["benchmark_ma_long"]
    if i < long_period:
        return False
    short_ma = df.iloc[i - short_period + 1:i + 1]["close"].mean()
    long_ma = df.iloc[i - long_period + 1:i + 1]["close"].mean()
    return short_ma < long_ma


def fill_price(close_price, slippage_pct, is_buy):
    if is_buy:
        return close_price * (1 + slippage_pct / 100)
    return close_price * (1 - slippage_pct / 100)


def get_tushare_client():
    global _pro
    if _pro is None:
        _pro = get_tushare_pro()
    return _pro


def load_candidates():
    import sys; sys.path.insert(0, str(BASE_DIR))
    from common import load_fresh_cache
    data, meta = load_fresh_cache(CANDIDATE_POOL_FILE, max_age_hours=24, allow_stale=True)
    if data is None:
        return []
    items = data if isinstance(data, list) else []
    return [(item["code"], item["name"]) for item in items if item.get("code") and item.get("name")]


def get_data(code, start_date=None, end_date=None):
    df = fetch_daily_bars(get_tushare_client(), code, start_date or years_ago_ymd(3), end_date or today_ymd(), min_rows=160)
    if df is None or df.empty:
        raise RuntimeError("历史数据不足")
    df["vol_ma20"] = df["volume"].rolling(20).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma20"].replace(0, float("nan"))
    df["price_ma20"] = df["close"].rolling(20).mean()
    df["pct_change"] = df["close"].pct_change() * 100
    return df.dropna()


def run_rule_strategy(df, buy_rule, sell_rule, risk_config=None):
    risk = dict(RISK_CONFIG)
    if risk_config:
        risk.update(risk_config)
    cash = INITIAL_CASH
    position = 0
    entry_price = 0
    peak_equity = INITIAL_CASH
    day_start_equity = INITIAL_CASH
    current_day = None
    halted = False       # 回撤熔断：永久停止
    daily_halted = False # 日限熔断：当日停止，次日重置
    prev_equity = INITIAL_CASH   # 上一根 K 线收盘时的权益（日限熔断的基准）
    for i in range(20, len(df)):
        row = df.iloc[i]
        trade_day = row.name.date()
        mark_price = fill_price(row["close"], risk["sell_slippage_pct"], False)
        equity = cash + position * mark_price
        peak_equity = max(peak_equity, equity)
        if current_day != trade_day:
            current_day = trade_day
            # 日限基准必须是「上一根 K 线收盘权益」，不能用当日 equity
            # （当日 equity 就含了当日 close，两者相减恒为 0，日限永不触发）
            day_start_equity = prev_equity
            daily_halted = False  # 新交易日，重置日限熔断
        prev_equity = equity      # 必须在任何 continue 之前更新，否则会被跳过
        drawdown_pct = (peak_equity - equity) / peak_equity * 100 if peak_equity else 0
        daily_loss_pct = (day_start_equity - equity) / day_start_equity * 100 if day_start_equity else 0
        if drawdown_pct >= risk["max_drawdown_pct"]:
            halted = True
            if position > 0 and not (risk["block_sell_on_limit_down"] and is_limit_down(df, i, risk)):
                cash += position * mark_price
                position = 0
                entry_price = 0
            continue
        if daily_loss_pct >= risk["daily_loss_limit_pct"]:
            daily_halted = True
            if position > 0 and not (risk["block_sell_on_limit_down"] and is_limit_down(df, i, risk)):
                cash += position * mark_price
                position = 0
                entry_price = 0
            continue
        if position > 0:
            pnl_pct = (mark_price - entry_price) / entry_price * 100
            if pnl_pct <= risk["stop_loss_pct"] or (risk["take_profit_pct"] is not None and pnl_pct >= risk["take_profit_pct"]):
                if not (risk["block_sell_on_limit_down"] and is_limit_down(df, i, risk)):
                    cash += position * mark_price
                    position = 0
                    entry_price = 0
                continue
            if sell_rule(row, df, i):
                if not (risk["block_sell_on_limit_down"] and is_limit_down(df, i, risk)):
                    cash += position * mark_price
                    position = 0
                    entry_price = 0
                continue
        if halted or daily_halted or position > 0:
            continue
        if risk["disable_buys_in_bear_market"] and in_bear_market(df, i, risk):
            continue
        if risk["block_buy_on_limit_up"] and is_limit_up(df, i, risk):
            continue
        if buy_rule(row, df, i):
            buy_price = fill_price(row["close"], risk["buy_slippage_pct"], True)
            budget = min(cash, INITIAL_CASH * risk["max_position_pct"])
            shares = int(budget / buy_price / 100) * 100
            if shares > 0:
                position = shares
                cash -= position * buy_price
                entry_price = buy_price
    if position > 0:
        cash += position * fill_price(df.iloc[-1]["close"], risk["sell_slippage_pct"], False)
    return (cash - INITIAL_CASH) / INITIAL_CASH * 100


def strategy_vol_price_up(df, risk_config=None):
    return run_rule_strategy(
        df,
        lambda row, _df, _i: row["vol_ratio"] > 1.5 and row["pct_change"] > 2,
        lambda row, _df, _i: row["vol_ratio"] < 0.5 and row["pct_change"] < -2,
        risk_config,
    )


def strategy_vol_pullback(df, risk_config=None):
    return run_rule_strategy(
        df,
        lambda row, _df, _i: abs(row["close"] - row["price_ma20"]) / row["price_ma20"] < 0.05 and row["vol_ratio"] < 0.7,
        lambda row, _df, _i: row["vol_ratio"] > 1.5 and row["close"] < row["price_ma20"],
        risk_config,
    )


def strategy_breakout_vol(df, risk_config=None):
    return run_rule_strategy(
        df,
        lambda row, data, i: row["close"] > data.iloc[i - 20:i]["high"].max() and row["vol_ratio"] > 1.3,
        lambda row, data, i: row["close"] < data.iloc[i - 20:i]["high"].max() * 0.95,
        risk_config,
    )


def strategy_buy_hold(df, risk_config=None):
    return run_rule_strategy(
        df,
        lambda row, _df, i: i == 20,
        lambda row, _df, _i: False,
        risk_config,
    )


def strategy_stop_loss(df, risk_config=None):
    custom_risk = dict(RISK_CONFIG)
    if risk_config:
        custom_risk.update(risk_config)
    custom_risk["take_profit_pct"] = 20.0
    custom_risk["stop_loss_pct"] = -5.0
    return run_rule_strategy(
        df,
        lambda row, _df, i: i == 20,
        lambda row, _df, _i: False,
        custom_risk,
    )


def score_stock(code, name):
    try:
        df = get_data(code)
        if len(df) < 50:
            return None
        latest = df.iloc[-1]
        trend_score = 0
        if latest["close"] > latest["price_ma20"]:
            trend_score += 2
        if latest["vol_ratio"] > 1.2:
            trend_score += 1
        if latest["pct_change"] > 0:
            trend_score += 1
        change_20d = (latest["close"] - df.iloc[-20]["close"]) / df.iloc[-20]["close"] * 100
        return {
            "code": code,
            "name": name,
            "price": latest["close"],
            "trend_score": trend_score,
            "change_20d": change_20d,
            "df": df,
        }
    except Exception as e:
        logger.warning("score_stock %s(%s) failed: %s", code, name, e)
        return None


def evaluate_strategy_out_of_sample(df, strategy_fn, split_ratio=0.7):
    split = max(40, int(len(df) * split_ratio))
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]
    return strategy_fn(train_df, RISK_CONFIG), strategy_fn(test_df, RISK_CONFIG)


def find_best_strategy(df):
    strategy_fns = {
        "买入持有": strategy_buy_hold,
        "放量上涨": strategy_vol_price_up,
        "缩量回调": strategy_vol_pullback,
        "突破放量": strategy_breakout_vol,
        "止盈止损": strategy_stop_loss,
    }
    scored = {}
    for name, strategy_fn in strategy_fns.items():
        train_return, test_return = evaluate_strategy_out_of_sample(df, strategy_fn)
        scored[name] = {"train_return": train_return, "test_return": test_return}
    best_name = max(scored, key=lambda name: scored[name]["test_return"])
    return best_name, scored[best_name], scored


def run_auto_trade(candidates=None):
    candidates = candidates or load_candidates()
    take_profit_label = "关闭" if RISK_CONFIG["take_profit_pct"] is None else f"{RISK_CONFIG['take_profit_pct']:.1f}%"
    print("=" * 70)
    print("智能选股 + 策略匹配系统")
    print("=" * 70)
    print(
        f"风控: 单票{RISK_CONFIG['max_position_pct'] * 100:.0f}% 止损{RISK_CONFIG['stop_loss_pct']:.1f}% "
        f"止盈{take_profit_label} 回撤熔断{RISK_CONFIG['max_drawdown_pct']:.1f}% 单日亏损{RISK_CONFIG['daily_loss_limit_pct']:.1f}%"
    )
    print("\n📊 第一步：筛选强势股...")
    scored = []
    for code, name in candidates:
        result = score_stock(code, name)
        if result:
            scored.append(result)
    scored.sort(key=lambda x: x["trend_score"], reverse=True)
    print("\n🏆 强势股排名:")
    for i, stock in enumerate(scored[:10], 1):
        print(f"  {i}. {stock['name']} ({stock['code']}) - 评分:{stock['trend_score']} 20日涨幅:{stock['change_20d']:+.1f}%")
    print("\n📈 第二步：样本外匹配最佳策略...")
    print("-" * 86)
    results = []
    for stock in scored[:10]:
        best_name, best_metrics, all_strategies = find_best_strategy(stock["df"])
        results.append({
            "name": stock["name"],
            "code": stock["code"],
            "price": stock["price"],
            "change_20d": stock["change_20d"],
            "best_strategy": best_name,
            "best_train_return": best_metrics["train_return"],
            "best_test_return": best_metrics["test_return"],
            "all_strategies": all_strategies,
        })
    results.sort(key=lambda x: x["best_test_return"], reverse=True)
    print(f"\n{'股票':<10} {'现价':<8} {'20日涨幅':<10} {'最佳策略':<10} {'训练期':<10} {'验证期':<10}")
    print("-" * 72)
    for result in results:
        print(
            f"{result['name']:<10} {result['price']:<8.2f} {result['change_20d']:+.1f}%      {result['best_strategy']:<10} "
            f"{result['best_train_return']:+.1f}%     {result['best_test_return']:+.1f}%"
        )
    if not results:
        return []
    top = results[0]
    print("\n" + "=" * 70)
    # 措辞刻意避开「推荐/现价/涨幅」这类容易被读成荐股的说法。
    # 这个函数输出的是「历史上哪个策略在这只票上样本外表现相对好」，不是交易建议。
    print("📊 样本外表现相对较好的组合（纯历史回测结果，不构成任何投资建议）:")
    print(f"\n  标的: {top['name']} ({top['code']})")
    print(f"  策略: {top['best_strategy']}")
    print(f"  样本外收益: {top['best_test_return']:+.1f}%（历史回测，不代表未来）")
    print("\n📋 所有策略样本外结果:")
    for name, metrics in top["all_strategies"].items():
        print(f"  {name}: 训练期 {metrics['train_return']:+.1f}% | 验证期 {metrics['test_return']:+.1f}%")
    return results


def main():
    run_auto_trade()


if __name__ == "__main__":
    main()
