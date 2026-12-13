#!/usr/bin/env python3
"""
统一交易记录模块 — 虚拟盘所有交易的唯一写入入口
==================================================

取代：
  - sim_trade.py 直写 ~/mnt/synology/data/finance/positions.json  ☠️
  - intraday_paper.py 直写 intraday_trades.jsonl                  ☠️
  - quant/positions.json（daemon 双写）                            ☠️

之后：
  - 所有买卖操作只通过 TradeRecorder 写入 intraday_trades.jsonl
  - 持仓通过 data_service.get_current_holdings() 从 trades 重建
  - 现金余额从 trades 反算：initial_cash + 卖出收入 - 买入支出

设计原则：
  - 只追加，不修改 history（immutable append-only log）
  - JSONL 格式，每行一条交易，人类可读
  - 禁止任何模块绕过此模块直接写 JSONL 或 positions.json
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ── 常量 ──────────────────────────────────────────────────
DEFAULT_INITIAL_CASH = 100_000.0

COMMISSION_RATE = 0.0003     # 佣金 0.03% 双边
COMMISSION_MIN = 5.0         # 单笔最低 5 元
STAMP_TAX_RATE = 0.0005      # 印花税 0.05% 仅卖方
TRANSFER_FEE_RATE = 0.00001  # 过户费 0.001% 沪市


def _is_sh(code: str) -> bool:
    """判断是否沪市股票（需过户费）。"""
    if not code:
        return False
    s = str(code).upper()
    return s.endswith(".SH") or s.startswith("6")


def compute_buy_fee(price: float, shares: int, code: str = "") -> float:
    """计算买入手续费（佣金+过户费）。"""
    gross = price * shares
    commission = max(gross * COMMISSION_RATE, COMMISSION_MIN)
    transfer = gross * TRANSFER_FEE_RATE if _is_sh(code) else 0.0
    return round(commission + transfer, 2)


def compute_sell_fee(price: float, shares: int, code: str = "") -> float:
    """计算卖出手续费（佣金+印花税+过户费）。"""
    gross = price * shares
    commission = max(gross * COMMISSION_RATE, COMMISSION_MIN)
    stamp = gross * STAMP_TAX_RATE
    transfer = gross * TRANSFER_FEE_RATE if _is_sh(code) else 0.0
    return round(commission + stamp + transfer, 2)


def trade_dedup_key(trade: dict) -> tuple:
    """用于重放交易日志的去重键，避免同秒不同单被误吞。"""
    return (
        trade.get("action"),
        trade.get("code"),
        trade.get("ts"),
        int(trade.get("shares", 0) or 0),
        round(float(trade.get("price", 0) or 0), 4),
        round(float(trade.get("fee", 0) or 0), 2),
    )


class TradeRecorder:
    """统一交易记录器 — 虚拟盘所有买卖的统一写入入口。

    用法:
        recorder = TradeRecorder()
        recorder.record_buy(
            code="000001.SZ", name="平安银行", price=12.34, shares=500,
            reason="金叉信号", bid_at_trade=12.33, ask_at_trade=12.35,
            mid_at_trade=12.34,
        )
        recorder.record_sell(
            code="000001.SZ", name="平安银行", price=13.00, shares=500,
            reason="止盈+5.35%", bid_at_trade=12.99, ask_at_trade=13.01,
            mid_at_trade=13.00,
        )

    获取当前状态:
        cash = recorder.cash          # 当前现金
        holdings = recorder.holdings  # {code: {name, shares, total_cost, buy_date}}
        recorder.get_total_assets(market_prices)  # 总资产（含市值）
    """

    def __init__(
        self,
        trades_path: Optional[Path] = None,
        initial_cash: float = DEFAULT_INITIAL_CASH,
    ):
        self.trades_path = Path(trades_path) if trades_path else (
            Path(__file__).resolve().parent / "intraday_trades.jsonl"
        )
        self.initial_cash = initial_cash
        
        # 运行时状态（从 trades 重建）
        self._holdings: dict[str, dict] = {}  # code → {name, shares, total_cost, buy_date}
        self._cash: float = initial_cash
        self._reloaded = False
        self._has_integrity_warnings = False   # 重放时是否发现数据异常

    # ── 属性 ──────────────────────────────────────────────

    @property
    def cash(self) -> float:
        """当前可用现金。"""
        self._ensure_loaded()
        return round(self._cash, 2)

    @property
    def holdings(self) -> dict[str, dict]:
        """当前持仓。{code: {name, shares, total_cost, buy_date}}"""
        self._ensure_loaded()
        return dict(self._holdings)

    def get_holdings_list(self) -> list[dict]:
        """持仓列表，含 avg_cost。"""
        self._ensure_loaded()
        result = []
        for code, h in self._holdings.items():
            if h["shares"] > 0:
                result.append({
                    "code": code,
                    "name": h["name"],
                    "shares": h["shares"],
                    "avg_cost": round(h["total_cost"] / h["shares"], 3),
                    "buy_date": h["buy_date"],
                })
        return result

    def get_total_assets(self, market_prices: dict[str, float]) -> float:
        """计算总资产 = 现金 + 持仓市值。

        Args:
            market_prices: {code: current_price}
        """
        self._ensure_loaded()
        total = self._cash
        for code, h in self._holdings.items():
            if h["shares"] > 0:
                price = market_prices.get(code)
                if price is None:
                    logger.warning("get_total_assets: %s 缺少市场价格，按 0 计算", code)
                    price = 0
                total += price * h["shares"]
        return round(total, 2)

    def can_sell(self, code: str) -> bool:
        """T+1 检查：该股票是否可以卖出。"""
        self._ensure_loaded()
        h = self._holdings.get(code)
        if not h or h["shares"] <= 0:
            return False
        today = datetime.now().strftime("%Y-%m-%d")
        return h.get("last_buy_date", h.get("buy_date")) != today

    # ── 核心操作 ──────────────────────────────────────────

    def record_buy(
        self,
        code: str,
        name: str,
        price: float,
        shares: int,
        reason: str = "",
        *,
        bid_at_trade: float = 0.0,
        ask_at_trade: float = 0.0,
        mid_at_trade: float = 0.0,
        volume_ratio: float = 0.0,
        extra: Optional[dict] = None,
    ) -> bool:
        """记录买入。返回 True 成功，False 资金不足。"""
        self._ensure_loaded()

        gross = price * shares
        fee = compute_buy_fee(price, shares, code)
        cost = gross + fee

        if cost > self._cash:
            logger.warning("资金不足：需要 %.2f，现有 %.2f", cost, self._cash)
            return False

        # 扣款
        self._cash -= cost

        # 更新持仓
        if code not in self._holdings:
            self._holdings[code] = {
                "name": name,
                "shares": 0,
                "total_cost": 0.0,
                "buy_date": datetime.now().strftime("%Y-%m-%d"),
                "last_buy_date": datetime.now().strftime("%Y-%m-%d"),
            }
        h = self._holdings[code]
        h["shares"] += shares
        h["total_cost"] += cost  # 含手续费的总成本
        h["last_buy_date"] = datetime.now().strftime("%Y-%m-%d")

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # 写日志
        record = {
            "action": "BUY",
            "code": code,
            "name": name,
            "price": round(price, 4),
            "shares": shares,
            "fee": fee,
            "reason": reason,
            "bid_at_trade": bid_at_trade,
            "ask_at_trade": ask_at_trade,
            "mid_at_trade": mid_at_trade,
            "volume_ratio": volume_ratio,
            "trade_date": datetime.now().strftime("%Y-%m-%d"),
            "ts": ts,
        }
        if extra:
            record.update(extra)
        self._append(record)

        logger.info("买入 %s(%s) %d股 @ %.2f 手续费 %.2f", name, code, shares, price, fee)
        return True

    def record_sell(
        self,
        code: str,
        name: str,
        price: float,
        shares: int,
        reason: str = "",
        *,
        bid_at_trade: float = 0.0,
        ask_at_trade: float = 0.0,
        mid_at_trade: float = 0.0,
        extra: Optional[dict] = None,
    ) -> dict | None:
        """记录卖出。返回 {'profit': float, 'fee': float, 'net': float} 或 None（失败）。

        profit 按平均成本法 + 双边手续费计算。
        """
        self._ensure_loaded()
        h = self._holdings.get(code)
        if not h or h["shares"] <= 0:
            logger.warning("没有 %s 的持仓", code)
            return None
        if shares > h["shares"]:
            logger.warning("持仓不足：有 %d，要卖 %d", h['shares'], shares)
            return None

        gross = price * shares
        fee = compute_sell_fee(price, shares, code)
        net = gross - fee

        # 按平均成本计算盈亏
        # avg_cost 已含买入手续费（total_cost = gross + buy_fee），因此只减卖出手续费
        avg_cost_per_share = h["total_cost"] / h["shares"] if h["shares"] > 0 else 0
        profit = round((price - avg_cost_per_share) * shares - fee, 2)

        # 更新持仓 & 现金
        self._cash += net
        h["shares"] -= shares
        h["total_cost"] -= avg_cost_per_share * shares
        if h["shares"] <= 0:
            del self._holdings[code]

        # 写日志
        record = {
            "action": "SELL",
            "code": code,
            "name": name,
            "price": round(price, 4),
            "shares": shares,
            "profit": profit,
            "fee": fee,
            "reason": reason,
            "bid_at_trade": bid_at_trade,
            "ask_at_trade": ask_at_trade,
            "mid_at_trade": mid_at_trade,
            "trade_date": datetime.now().strftime("%Y-%m-%d"),
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        if extra:
            record.update(extra)
        self._append(record)

        pct = (profit / (avg_cost_per_share * shares) * 100) if avg_cost_per_share and shares else 0
        logger.info("卖出 %s(%s) %d股 @ %.2f 盈亏 %+.2f (%+.2f%%)", name, code, shares, price, profit, pct)
        return {"profit": profit, "fee": fee, "net": net}

    # ── 内部方法 ──────────────────────────────────────────

    def _ensure_loaded(self):
        """懒加载：首次访问时从 trades 文件重建状态。"""
        if self._reloaded:
            return
        self._reload_from_file()
        self._reloaded = True

    def _reload_from_file(self):
        """从 intraday_trades.jsonl 重建持仓和现金。自动跳过重复记录。"""
        self._holdings = {}
        self._cash = self.initial_cash
        self._has_integrity_warnings = False

        if not self.trades_path.exists():
            return

        seen = set()  # 更细粒度去重，避免同秒不同单被误吞

        try:
            with open(self.trades_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        trade = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    # 去重：同秒同股同向但价格/股数/手续费不同的记录不能合并
                    dedup_key = trade_dedup_key(trade)
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)

                    code = trade.get("code", "")
                    action = trade.get("action")
                    shares = int(trade.get("shares", 0))
                    price = float(trade.get("price", 0))

                    if action == "BUY":
                        fee = float(trade.get("fee", 0))
                        cost = price * shares + fee
                        self._cash -= cost
                        if code not in self._holdings:
                            self._holdings[code] = {
                                "name": trade.get("name", ""),
                                "shares": 0,
                                "total_cost": 0.0,
                                "buy_date": trade.get("ts", "")[:10],
                                "last_buy_date": trade.get("ts", "")[:10],
                            }
                        h = self._holdings[code]
                        h["shares"] += shares
                        h["total_cost"] += cost
                        trade_date = trade.get("ts", "")[:10]
                        if trade_date:
                            h["last_buy_date"] = trade_date

                    elif action == "SELL":
                        fee = float(trade.get("fee", 0))
                        net = price * shares - fee

                        if code not in self._holdings:
                            logger.warning("TradeRecorder: reload 时 %s 卖出但无持仓记录，"
                                           "跳过现金增加 %.2f（疑似过剩卖出）", code, net)
                            self._has_integrity_warnings = True
                            continue

                        h = self._holdings[code]
                        # 截断过剩卖出：只卖实际持有的份额
                        effective_shares = min(shares, h["shares"])
                        if effective_shares < shares:
                            oversold = shares - effective_shares
                            oversold_net = price * oversold - fee * (oversold / shares)
                            logger.warning("TradeRecorder: reload 时 %s 过剩卖出 %d股，"
                                           "已截断，跳过现金 %.2f", code, oversold, oversold_net)
                            self._has_integrity_warnings = True
                            net -= oversold_net

                        self._cash += net
                        avg_cost = h["total_cost"] / h["shares"] if h["shares"] > 0 else 0
                        h["total_cost"] -= avg_cost * effective_shares
                        h["shares"] -= effective_shares
                        if h["shares"] <= 0:
                            del self._holdings[code]
        except Exception as e:
            logger.error("TradeRecorder: 重新加载 trades 文件失败: %s", e)
            self._holdings = {}
            self._cash = self.initial_cash

    def _append(self, record: dict):
        """追加一条交易到 JSONL 文件。flush+fsync 确保断电不丢。写入后回读验证。"""
        # 写入前校验必要字段
        required = {"action", "code", "price", "shares", "ts"}
        missing = required - set(record.keys())
        if missing:
            raise ValueError(f"TradeRecorder: record 缺少必要字段 {missing}")

        os.makedirs(self.trades_path.parent, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with open(self.trades_path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

        # 回读验证：最后一行应完整匹配
        with open(self.trades_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            last = json.loads(lines[-1].strip())
            for k in required:
                if last.get(k) != record.get(k):
                    raise RuntimeError(
                        f"TradeRecorder: 写入验证失败 — {k}: 期望 {record.get(k)}, 实际 {last.get(k)}"
                    )


# ── 模块级单例 ────────────────────────────────────────────

_recorder: TradeRecorder | None = None


def get_recorder(trades_path=None, initial_cash=DEFAULT_INITIAL_CASH) -> TradeRecorder:
    """获取全局 TradeRecorder 单例。"""
    global _recorder
    if _recorder is None:
        _recorder = TradeRecorder(
            trades_path=trades_path,
            initial_cash=initial_cash,
        )
    return _recorder
