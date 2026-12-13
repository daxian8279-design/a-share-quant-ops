#!/usr/bin/env python3

import json
import logging
import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import backtrader as bt
import pandas as pd
import tushare as ts

logger = logging.getLogger(__name__)


def session_minutes_elapsed(now=None):
    """A股连续竞价已过分钟数（上午 9:30-11:30 + 下午 13:00-15:00，共 240 分钟）。

    旧口径「当前钟点 - 9:30」把午休 90 分钟算进成交量分母，下午的每分钟均量
    被系统性低估。量比（=当日每分钟均量 ÷ 过去N日每分钟均量）依赖此分母。
    """
    now = now or datetime.now()
    t = now.hour * 60 + now.minute
    am_open, am_close = 9 * 60 + 30, 11 * 60 + 30
    pm_open, pm_close = 13 * 60, 15 * 60
    if t <= am_open:
        return 1
    if t <= am_close:
        return t - am_open
    if t <= pm_open:
        return 120
    if t <= pm_close:
        return 120 + (t - pm_open)
    return 240


def atomic_write_text(path, text, encoding="utf-8"):
    """Atomic write: 先写临时文件再 os.replace，避免半写损坏。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path, data, indent=2, ensure_ascii=False):
    """全量 JSON 原子写。append 类的 jsonl 不要用此函数。"""
    text = json.dumps(data, ensure_ascii=ensure_ascii, indent=indent)
    atomic_write_text(path, text)

DEFAULT_RISK_CONFIG = {
    "max_position_pct": 0.2,
    "stop_loss_pct": -8.0,
    "take_profit_pct": None,
    "max_drawdown_pct": 12.0,
    "daily_loss_limit_pct": 4.0,
    "buy_slippage_pct": 0.2,
    "sell_slippage_pct": 0.2,
    "block_buy_on_limit_up": True,
    "block_sell_on_limit_down": True,
    "limit_move_pct": 9.8,
    "disable_buys_in_bear_market": False,
    "benchmark_filter_enabled": False,
    "benchmark_ma_short": 20,
    "benchmark_ma_long": 60,
    "use_atr_trailing_stop": True,
    "atr_period": 14,
    "atr_stop_mult": 2.5,
    "lot_size": 100,
}


class PercentSizer(bt.Sizer):
    params = (("position_pct", 0.2), ("lot_size", 100))

    def _getsizing(self, comminfo, cash, data, isbuy):
        if not isbuy:
            return self.broker.getposition(data).size
        price = data.close[0]
        if price <= 0:
            return 0
        target_value = self.broker.getvalue() * self.params.position_pct
        max_affordable_value = min(target_value, cash)
        size = int(max_affordable_value / price / self.params.lot_size) * self.params.lot_size
        return max(size, 0)


def _daily_pct_change(data):
    prev_close = data.close[-1] if len(data) > 1 else None
    if not prev_close:
        return 0
    return (data.close[0] - prev_close) / prev_close * 100


def _is_limit_up(data, limit_move_pct):
    return _daily_pct_change(data) >= limit_move_pct


def _is_limit_down(data, limit_move_pct):
    return _daily_pct_change(data) <= -limit_move_pct


def _estimate_fill_price(close_price, slippage_pct, is_buy):
    if is_buy:
        return close_price * (1 + slippage_pct / 100)
    return close_price * (1 - slippage_pct / 100)


def _benchmark_is_bearish(strategy):
    benchmark_fast_ma = getattr(strategy, "benchmark_fast_ma", None)
    benchmark_slow_ma = getattr(strategy, "benchmark_slow_ma", None)
    if benchmark_fast_ma is None or benchmark_slow_ma is None:
        return False
    fast_value = benchmark_fast_ma[0]
    slow_value = benchmark_slow_ma[0]
    if pd.isna(fast_value) or pd.isna(slow_value):
        return False
    return fast_value < slow_value


def _load_token_from_dotenv():
    """读取 Tushare token。查找顺序：

      1. 环境变量 TUSHARE_TOKEN
      2. 项目根目录的 .env 文件（KEY=VALUE 或 export KEY=VALUE）
      3. 包所在目录的 .env 文件

    .env 已在 .gitignore 中，不会被提交。
    """
    import os

    env_val = os.environ.get("TUSHARE_TOKEN", "").strip()
    if env_val:
        return env_val

    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(os.path.dirname(here), ".env"),
        os.path.join(here, ".env"),
    ]
    for env_path in candidates:
        if not os.path.exists(env_path):
            continue
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if line.startswith("export "):
                        line = line[7:]
                    if "=" not in line:
                        continue
                    k, _, v = line.partition("=")
                    if k.strip() == "TUSHARE_TOKEN":
                        return v.strip().strip('"').strip("'")
        except Exception:
            continue
    return ""


def get_tushare_pro():
    # 优先从 .env 文件读（SSoT），进程中 env 可能滞后
    token = _load_token_from_dotenv()
    if not token:
        token = os.environ.get("TUSHARE_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "TUSHARE_TOKEN 未设置。请设置环境变量，或在项目根目录创建 .env：\n"
            "  TUSHARE_TOKEN=your_token_here"
        )
    ts.set_token(token)
    pro = ts.pro_api(token=token)
    # Patch: 旧 SDK (api.waditu.com) 与新 API (api.tushare.pro) 不兼容
    # URL 路径和请求格式都需要修正
    import requests as _r
    from functools import partial as _partial
    def _patched_query(self, api_name, fields='', **kwargs):
        req = {'api_name': api_name, 'token': self._DataApi__token,
               'params': kwargs, 'fields': fields}
        resp = _r.post('https://api.tushare.pro', json=req, timeout=self._DataApi__timeout)
        result = json.loads(resp.text)
        if result['code'] != 0:
            raise RuntimeError(result['msg'])
        data = result['data']
        return pd.DataFrame(data['items'], columns=data['fields'])
    pro.query = _patched_query.__get__(pro)
    return pro


def today_ymd():
    return datetime.now().strftime("%Y%m%d")


def days_ago_ymd(days):
    return (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")


def years_ago_ymd(years):
    return days_ago_ymd(years * 365)


def latest_trading_day_on_or_before(ref_date=None, pro=None, lookback_days=14):
    """返回 ref_date 当天或之前最近一个交易日（YYYYMMDD）。"""
    ref_date = ref_date or today_ymd()
    ref_dt = datetime.strptime(ref_date, "%Y%m%d")
    start_date = (ref_dt - timedelta(days=max(lookback_days, 1))).strftime("%Y%m%d")
    try:
        pro = pro or get_tushare_pro()
        cal = pro.trade_cal(exchange='SSE', start_date=start_date, end_date=ref_date, is_open='1')
        if cal is not None and not cal.empty:
            dates = sorted(cal['cal_date'].tolist())
            if dates:
                return dates[-1]
    except Exception:
        pass
    return ref_date


def previous_trading_day(ref_date=None, pro=None, lookback_days=14):
    """返回 ref_date 之前最近一个交易日（YYYYMMDD）。"""
    ref_date = ref_date or today_ymd()
    ref_dt = datetime.strptime(ref_date, "%Y%m%d")
    start_date = (ref_dt - timedelta(days=max(lookback_days, 1))).strftime("%Y%m%d")
    try:
        pro = pro or get_tushare_pro()
        cal = pro.trade_cal(exchange='SSE', start_date=start_date, end_date=ref_date, is_open='1')
        if cal is not None and not cal.empty:
            dates = sorted(cal['cal_date'].tolist())
            prev_dates = [d for d in dates if d < ref_date]
            if prev_dates:
                return prev_dates[-1]
            if dates:
                return dates[-1]
    except Exception:
        pass
    return (ref_dt - timedelta(days=1)).strftime("%Y%m%d")


# ═══════════════════════════════════════════════════════════════
# 统一缓存门禁层 — 所有文件缓存必须通过此接口读写
# ═══════════════════════════════════════════════════════════════

CACHE_SCHEMA_VERSION = 1


def load_fresh_cache(path, max_age_hours=24, allow_stale=False):
    """统一缓存读取门禁。自动校验新鲜度，过期告警。

    参数:
        path: Path 对象，缓存文件路径
        max_age_hours: 最大有效期（小时）
        allow_stale: True 时过期仍返回数据（仅告警），False 时返回 (None, None)

    返回: (data, meta) 或 (None, None)
        meta = {"date": "YYYYMMDD", "cached_at": "ISO时间", "stale": bool, "age_hours": float}
    """
    import math as _math
    path = Path(path)
    tag = path.name

    if not path.exists():
        return None, None

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, IOError) as e:
        logger.warning("[Cache] %s JSON 解析失败: %s", tag, e)
        return None, None

    # 检测新旧格式
    if not isinstance(raw, dict) or "_meta" not in raw:
        # 旧格式：无 _meta，假定数据即根对象
        logger.warning("[Cache] %s 旧格式（无 _meta），请迁移到统一缓存格式", tag)
        age_hours = _file_age_hours(path)
        meta = {"date": "unknown", "cached_at": "unknown", "stale": True, "age_hours": age_hours, "format": "legacy"}
        if allow_stale:
            return raw, meta
        return None, meta

    meta = raw["_meta"]
    data = raw.get("data")

    # 校验 schema
    if meta.get("schema_version", 0) != CACHE_SCHEMA_VERSION:
        logger.warning("[Cache] %s schema 版本不匹配 (cache=%s, current=%s)", tag, meta.get('schema_version'), CACHE_SCHEMA_VERSION)

    cache_date = meta.get("date", "")
    age_hours = _file_age_hours(path)
    meta["age_hours"] = age_hours

    if age_hours <= max_age_hours:
        meta["stale"] = False
        logger.debug("[Cache] %s 新鲜 (age=%.1fh, date=%s)", tag, age_hours, cache_date)
        return data, meta

    # 过期
    meta["stale"] = True
    log_fn = logger.error if age_hours > max_age_hours * 2 else logger.warning
    log_fn("[Cache] %s 过期 (age=%.1fh, date=%s, max=%sh)", tag, age_hours, cache_date, max_age_hours)

    if allow_stale:
        return data, meta
    return None, meta


def save_cache(path, data, date_str=None, meta_extra=None):
    """统一缓存写入。自动附加 _meta 元信息。

    参数:
        path: Path 对象
        data: 缓存数据（dict/list/any）
        date_str: 数据日期 YYYYMMDD，默认今天
        meta_extra: 额外元信息 dict
    """
    path = Path(path)
    if date_str is None:
        date_str = today_ymd()

    meta = {
        "date": date_str,
        "cached_at": datetime.now().isoformat(),
        "schema_version": CACHE_SCHEMA_VERSION,
    }
    if meta_extra:
        meta.update(meta_extra)

    payload = {"_meta": meta, "data": data}
    atomic_write_json(path, payload)


def _file_age_hours(path):
    """文件从修改到现在的小时数。"""
    import time as _time
    age_seconds = _time.time() - path.stat().st_mtime
    return age_seconds / 3600.0


def fetch_daily_bars(pro, ts_code, start_date, end_date=None, min_rows=0):
    df = pro.daily(ts_code=ts_code, start_date=start_date, end_date=end_date or today_ymd())
    if df is None or len(df) < min_rows:
        return None
    df = df.sort_values("trade_date")
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df.set_index("trade_date", inplace=True)
    df["vol"] = pd.to_numeric(df["vol"], errors="coerce")
    df = df.rename(columns={"vol": "volume"})
    return df[["open", "high", "low", "close", "volume"]].dropna()


def merge_risk_config(risk_config=None):
    config = dict(DEFAULT_RISK_CONFIG)
    if risk_config:
        config.update(risk_config)
    return config


def align_with_benchmark(df, benchmark_df=None):
    if benchmark_df is None:
        return df.copy(), None
    common_index = df.index.intersection(benchmark_df.index)
    if len(common_index) < 2:
        raise RuntimeError("标的与基准重叠样本不足")
    return df.loc[common_index].copy(), benchmark_df.loc[common_index].copy()


def configure_backtest(cerebro, initial_cash=100000, commission=0.0005, slippage=0.0, risk_config=None):
    risk = merge_risk_config(risk_config)
    cerebro.broker.setcash(initial_cash)
    cerebro.broker.setcommission(commission=commission)
    cerebro.broker.set_slippage_perc(slippage)
    cerebro.addsizer(PercentSizer, position_pct=risk["max_position_pct"], lot_size=risk["lot_size"])


def add_default_analyzers(cerebro):
    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.SharpeRatio_A, _name="sharpe")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")


def _nested_get(data, *keys, default=None):
    current = data
    for key in keys:
        if current is None:
            return default
        if isinstance(current, dict):
            current = current.get(key)
        else:
            current = getattr(current, key, None)
    return default if current is None else current


def _merge_strategy_params(strategy_class, extra_params):
    raw_params = getattr(strategy_class, "params", ())
    if hasattr(raw_params, "_getitems"):
        current_params = list(raw_params._getitems())
    else:
        current_params = list(raw_params)
    existing = {name for name, _ in current_params}
    for item in extra_params:
        if item[0] not in existing:
            current_params.append(item)
    return tuple(current_params)


def wrap_strategy_with_risk(strategy_class):
    extra_params = (
        ("stop_loss_pct", DEFAULT_RISK_CONFIG["stop_loss_pct"]),
        ("take_profit_pct", DEFAULT_RISK_CONFIG["take_profit_pct"]),
        ("max_drawdown_pct", DEFAULT_RISK_CONFIG["max_drawdown_pct"]),
        ("daily_loss_limit_pct", DEFAULT_RISK_CONFIG["daily_loss_limit_pct"]),
        ("buy_slippage_pct", DEFAULT_RISK_CONFIG["buy_slippage_pct"]),
        ("sell_slippage_pct", DEFAULT_RISK_CONFIG["sell_slippage_pct"]),
        ("block_buy_on_limit_up", DEFAULT_RISK_CONFIG["block_buy_on_limit_up"]),
        ("block_sell_on_limit_down", DEFAULT_RISK_CONFIG["block_sell_on_limit_down"]),
        ("limit_move_pct", DEFAULT_RISK_CONFIG["limit_move_pct"]),
        ("disable_buys_in_bear_market", DEFAULT_RISK_CONFIG["disable_buys_in_bear_market"]),
        ("benchmark_filter_enabled", DEFAULT_RISK_CONFIG["benchmark_filter_enabled"]),
        ("benchmark_ma_short", DEFAULT_RISK_CONFIG["benchmark_ma_short"]),
        ("benchmark_ma_long", DEFAULT_RISK_CONFIG["benchmark_ma_long"]),
        ("use_atr_trailing_stop", DEFAULT_RISK_CONFIG["use_atr_trailing_stop"]),
        ("atr_period", DEFAULT_RISK_CONFIG["atr_period"]),
        ("atr_stop_mult", DEFAULT_RISK_CONFIG["atr_stop_mult"]),
    )

    class RiskManagedStrategy(strategy_class):
        params = _merge_strategy_params(strategy_class, extra_params)

        def __init__(self):
            super().__init__()
            self._entry_price = None
            self._risk_halted = False   # 回撤熔断：永久停止
            self._daily_halted = False  # 日限熔断：当日停止，次日重置
            self._peak_value = None
            self._current_date = None
            self._day_start_value = None
            self._peak_trade_price = None
            self.atr = bt.indicators.ATR(self.data, period=self.params.atr_period) if self.params.use_atr_trailing_stop else None
            self.benchmark_fast_ma = None
            self.benchmark_slow_ma = None
            if len(self.datas) > 1 and self.params.benchmark_filter_enabled:
                self.benchmark_fast_ma = bt.indicators.SMA(self.datas[1].close, period=self.params.benchmark_ma_short)
                self.benchmark_slow_ma = bt.indicators.SMA(self.datas[1].close, period=self.params.benchmark_ma_long)

        def notify_order(self, order):
            parent = getattr(super(), "notify_order", None)
            if parent:
                parent(order)
            if order.status != order.Completed:
                return
            if order.isbuy():
                self._entry_price = order.executed.price
                self._peak_trade_price = order.executed.price
            elif not self.position:
                self._entry_price = None
                self._peak_trade_price = None

        def _update_risk_state(self):
            value = self.broker.getvalue()
            current_date = self.data.datetime.date(0)
            if self._peak_value is None:
                self._peak_value = value
            self._peak_value = max(self._peak_value, value)
            if self._current_date != current_date:
                self._current_date = current_date
                self._day_start_value = value
                self._daily_halted = False  # 新交易日，重置日限熔断
            drawdown_pct = (self._peak_value - value) / self._peak_value * 100 if self._peak_value else 0
            daily_loss_pct = (self._day_start_value - value) / self._day_start_value * 100 if self._day_start_value else 0
            return drawdown_pct, daily_loss_pct

        def _should_block_sell(self):
            return self.params.block_sell_on_limit_down and _is_limit_down(self.data, self.params.limit_move_pct)

        def _apply_risk_rules(self):
            drawdown_pct, daily_loss_pct = self._update_risk_state()
            if self.position and self._entry_price:
                mark_price = _estimate_fill_price(self.data.close[0], self.params.sell_slippage_pct, False)
                self._peak_trade_price = max(self._peak_trade_price or mark_price, self.data.high[0])
                pnl_pct = (mark_price - self._entry_price) / self._entry_price * 100
                if self.params.use_atr_trailing_stop and self.atr is not None and not pd.isna(self.atr[0]):
                    trailing_stop = self._peak_trade_price - self.atr[0] * self.params.atr_stop_mult
                    if mark_price <= trailing_stop:
                        if not self._should_block_sell():
                            self.close()
                        return True
                if pnl_pct <= self.params.stop_loss_pct:
                    if not self._should_block_sell():
                        self.close()
                    return True
                if self.params.take_profit_pct is not None and pnl_pct >= self.params.take_profit_pct:
                    if not self._should_block_sell():
                        self.close()
                    return True
            if drawdown_pct >= self.params.max_drawdown_pct:
                self._risk_halted = True
                if self.position and not self._should_block_sell():
                    self.close()
                return True
            if self.params.daily_loss_limit_pct is not None and daily_loss_pct >= self.params.daily_loss_limit_pct:
                self._daily_halted = True
                if self.position and not self._should_block_sell():
                    self.close()
                return True
            return self._risk_halted or self._daily_halted

        def next(self):
            if self._apply_risk_rules():
                return
            if not self.position:
                if self.params.benchmark_filter_enabled and _benchmark_is_bearish(self):
                    return
                if self.params.disable_buys_in_bear_market and _benchmark_is_bearish(self):
                    return
                if self.params.block_buy_on_limit_up and _is_limit_up(self.data, self.params.limit_move_pct):
                    return
            super().next()

    RiskManagedStrategy.__name__ = f"{strategy_class.__name__}RiskManaged"
    return RiskManagedStrategy


def split_train_test(df, split_ratio=0.7, min_train_rows=120, warmup_rows=60):
    if df is None or len(df) < min_train_rows + warmup_rows + 1:
        raise RuntimeError("样本不足，无法做样本外验证")
    split = max(min_train_rows, int(len(df) * split_ratio))
    split = min(split, len(df) - 1)
    train_df = df.iloc[:split].copy()
    # 测试集必须严格从 split 开始，不能往前吃 warmup_rows 行。
    # 理由：那几行同时属于训练集，它们的收益会被算进样本外成绩 = 样本泄露。
    # 指标预热由回测引擎自己处理（backtrader 的指标在 warmup 期不产生信号），
    # 代价是测试集前若干根 bar 不交易——这也是实盘的真实情况（实盘同样没有前置均线）。
    test_df = df.iloc[split:].copy()
    return train_df, test_df, split, warmup_rows


def extract_backtest_metrics(result, broker, initial_cash):
    strategy = result[0]
    final_value = broker.getvalue()
    returns = strategy.analyzers.returns.get_analysis()
    drawdown = strategy.analyzers.drawdown.get_analysis()
    sharpe = strategy.analyzers.sharpe.get_analysis()
    trades = strategy.analyzers.trades.get_analysis()
    closed_trades = _nested_get(trades, "total", "closed", default=0) or 0
    won_trades = _nested_get(trades, "won", "total", default=0) or 0
    return {
        "initial": initial_cash,
        "final": final_value,
        "return_pct": (final_value - initial_cash) / initial_cash * 100,
        "annual_return_pct": returns.get("rnorm100"),
        "max_drawdown_pct": _nested_get(drawdown, "max", "drawdown"),
        "sharpe_ratio": sharpe.get("sharperatio"),
        "closed_trades": int(closed_trades),
        "win_rate_pct": won_trades / closed_trades * 100 if closed_trades else 0,
    }


def backtest_strategy(df, strategy_class, initial_cash=100000, strategy_kwargs=None, risk_config=None, benchmark_df=None):
    risk = merge_risk_config(risk_config)
    aligned_df, aligned_benchmark_df = align_with_benchmark(df, benchmark_df)
    risk_managed_class = wrap_strategy_with_risk(strategy_class)
    strategy_risk_kwargs = {
        "stop_loss_pct": risk["stop_loss_pct"],
        "take_profit_pct": risk["take_profit_pct"],
        "max_drawdown_pct": risk["max_drawdown_pct"],
        "daily_loss_limit_pct": risk["daily_loss_limit_pct"],
        "buy_slippage_pct": risk["buy_slippage_pct"],
        "sell_slippage_pct": risk["sell_slippage_pct"],
        "block_buy_on_limit_up": risk["block_buy_on_limit_up"],
        "block_sell_on_limit_down": risk["block_sell_on_limit_down"],
        "limit_move_pct": risk["limit_move_pct"],
        "disable_buys_in_bear_market": risk["disable_buys_in_bear_market"],
        "benchmark_filter_enabled": risk["benchmark_filter_enabled"],
        "benchmark_ma_short": risk["benchmark_ma_short"],
        "benchmark_ma_long": risk["benchmark_ma_long"],
        "use_atr_trailing_stop": risk["use_atr_trailing_stop"],
        "atr_period": risk["atr_period"],
        "atr_stop_mult": risk["atr_stop_mult"],
    }
    cerebro = bt.Cerebro()
    cerebro.adddata(bt.feeds.PandasData(dataname=aligned_df))
    if aligned_benchmark_df is not None:
        cerebro.adddata(bt.feeds.PandasData(dataname=aligned_benchmark_df))
    cerebro.addstrategy(risk_managed_class, **strategy_risk_kwargs, **(strategy_kwargs or {}))
    configure_backtest(cerebro, initial_cash=initial_cash, risk_config=risk)
    add_default_analyzers(cerebro)
    result = cerebro.run()
    return extract_backtest_metrics(result, cerebro.broker, initial_cash)


def backtest_strategy_out_of_sample(df, strategy_class, initial_cash=100000, strategy_kwargs=None, risk_config=None, split_ratio=0.7, benchmark_df=None):
    aligned_df, aligned_benchmark_df = align_with_benchmark(df, benchmark_df)
    train_df, test_df, split, warmup_rows = split_train_test(aligned_df, split_ratio=split_ratio)
    train_benchmark_df = aligned_benchmark_df.iloc[:split].copy() if aligned_benchmark_df is not None else None
    # 基准同样严格对齐测试集，不重叠训练段
    test_benchmark_df = aligned_benchmark_df.iloc[split:].copy() if aligned_benchmark_df is not None else None
    train_metrics = backtest_strategy(train_df, strategy_class, initial_cash=initial_cash, strategy_kwargs=strategy_kwargs, risk_config=risk_config, benchmark_df=train_benchmark_df)
    test_metrics = backtest_strategy(test_df, strategy_class, initial_cash=initial_cash, strategy_kwargs=strategy_kwargs, risk_config=risk_config, benchmark_df=test_benchmark_df)
    return train_metrics, test_metrics
