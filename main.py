"""
Hourly Solana Trading Bot Sprint.

Window: 3 whole UTC days of hourly bars (72 scored bars) across
seven Solana assets, recorded after entries close. Places go by
net PnL, a prize needs beating buy-and-hold, and the guardrails
want at least 8 trades and at most 25% maximum drawdown.

Design choices, aimed at a short forward window nobody has seen:
  * No fitted parameters. A 72-bar window is mostly regime, not
    signal, so the bot reads the regime instead of memorising one:
    multi-horizon momentum (6h, 12h, 24h log returns, nearer
    horizons weighted more) minus a volatility penalty, gated by
    a 24h EMA trend filter. In a falling tape the gate keeps the
    bot in cash, which is how it beats buy-and-hold there; in a
    rising tape it concentrates in the two strongest names.
  * Concentration with a leash: top 4 by score, sized inverse to
    realised volatility, total exposure capped near 90% of
    equity and each name under the harness weight cap (25% a
    name, so fewer than four names could not even reach full
    exposure and would lag buy-and-hold in any broad rally),
    so one memecoin gap cannot breach the drawdown guardrail
    alone.
  * Rebalance every 6 bars, not every bar: hourly DEX bars carry
    modelled slippage plus constant-product impact, so churn is
    a tax. Six hours is fast enough to leave a broken trend and
    slow enough to keep the tax small. A hard exit also fires
    between rebalances if a position falls 9% under its cost.
  * Trade-count guardrail: if late in the window fewer than 10
    orders have been sent, small rotations in the strongest name
    top the count up -- a guardrail miss ranks below every entry
    that meets it, which costs more than a few small fees.
  * Deterministic: no clock, no environment, no randomness. The
    two grading runs must produce byte-identical action logs.

The wire protocol is the kit SDK, vendored unchanged in
vendor/makefun_bars.py as the kit instructs.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

TOP_N = 4
REBALANCE_EVERY = 6
EXPOSURE = 0.90
STOP_LOSS = 0.09
MAX_SLIPPAGE_BPS = 500
SCORE_FLOOR = 0.002

history = {}          # symbol -> [close, ...] one per batch
pending_buys = None   # target symbols to buy after sells fill
orders_sent = 0
next_rebalance = None


def log_returns(closes, span):
    if len(closes) <= span or closes[-1 - span] <= 0:
        return None
    return math.log(closes[-1] / closes[-1 - span])


def ema(closes, span):
    if not closes:
        return None
    k = 2.0 / (span + 1)
    value = float(closes[0])
    for close in closes[1:]:
        value += k * (close - value)
    return value


def realised_vol(closes, span=24):
    window = closes[-(span + 1):]
    if len(window) < 8:
        return None
    rets = [math.log(b / a) for a, b in zip(window, window[1:])
            if a > 0 and b > 0]
    if len(rets) < 7:
        return None
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return math.sqrt(var)


def score(symbol):
    """Momentum minus vol penalty, or None if not yet readable."""
    closes = history.get(symbol, [])
    if len(closes) < 25 or closes[-1] is None:
        return None
    clean = [c for c in closes if c is not None]
    if len(clean) < 25:
        return None
    r6 = log_returns(clean, 6)
    r12 = log_returns(clean, 12)
    r24 = log_returns(clean, 24)
    vol = realised_vol(clean)
    trend = ema(clean, 24)
    if None in (r6, r12, r24, vol, trend):
        return None
    if clean[-1] < trend:
        return None            # below trend: not a long candidate
    momentum = 0.5 * r6 + 0.3 * r12 + 0.2 * r24
    return momentum - 0.35 * vol, vol


def ranked(state):
    scored = []
    for entry in state.hello["symbols"]:
        symbol = entry["symbol"]
        result = score(symbol)
        if result is not None and result[0] > SCORE_FLOOR:
            scored.append((result[0], result[1], symbol))
    scored.sort(key=lambda item: (-item[0], item[2]))
    return scored[:TOP_N]


def buys(state, targets):
    """Vol-inverse sized buys for target symbols not already held."""
    global orders_sent
    caps = state.hello["caps"]
    fees = state.hello["fees"]
    room = TOP_N - len(state.positions)
    coming = [(s, v) for _, v, s in targets
              if s not in state.positions][:max(0, room)]
    if not coming or state.cash <= 0:
        return []
    budget = min(state.cash, int(state.equity * EXPOSURE))
    weights = [1.0 / max(vol, 0.004) for _, vol in coming]
    total = sum(weights)
    orders = []
    for (symbol, _vol), weight in zip(coming, weights):
        slice_units = int(budget * weight / total)
        slice_units = min(slice_units, state.weight_room(symbol))
        if slice_units < int(fees["min_notional_quote_units"]):
            continue
        orders.append({"side": "buy", "symbol": symbol,
                       "notional_quote_units": slice_units,
                       "max_slippage_bps": MAX_SLIPPAGE_BPS})
    orders = orders[:caps["max_orders_per_bar"]]
    orders_sent += len(orders)
    return orders


def sells(state, symbols):
    global orders_sent
    orders = []
    for symbol in symbols:
        holding = state.positions.get(symbol)
        if holding is not None and holding.qty > 0:
            orders.append({"side": "sell", "symbol": symbol,
                           "qty": holding.qty,
                           "max_slippage_bps": MAX_SLIPPAGE_BPS})
    orders = orders[:state.hello["caps"]["max_orders_per_bar"]]
    orders_sent += len(orders)
    return orders


def stop_loss_exits(state):
    """Positions 9% under cost leave immediately, rebalance or not."""
    out = []
    for symbol, holding in state.positions.items():
        value = state.value(symbol, holding.qty)
        if holding.cost > 0 and value < holding.cost * (1 - STOP_LOSS):
            out.append(symbol)
    return out


def guardrail_top_up(state):
    """Late window, too few orders: rotate a small slice.

    Only fires when the trade-count guardrail is genuinely at
    risk (scored bar 60 of an expected 72, under 10 orders), and
    only in a name already held or the strongest ranked name, so
    the top-up trades with the trend instead of against it.
    """
    global orders_sent
    scored_bar = state.seq - state.warmup_bars
    if scored_bar < 60 or orders_sent >= 10 or state.warming_up:
        return []
    if state.positions:
        symbol = sorted(state.positions)[0]
        holding = state.positions[symbol]
        part = holding.qty // 4
        if part > 0:
            orders_sent += 1
            return [{"side": "sell", "symbol": symbol, "qty": part,
                     "max_slippage_bps": MAX_SLIPPAGE_BPS}]
        return []
    targets = ranked(state)
    if targets:
        return buys(state, targets[:1])
    return []


def on_hello(state):
    global next_rebalance
    next_rebalance = max(24, state.warmup_bars)


def on_batch(state, batch):
    global pending_buys, next_rebalance, orders_sent
    for entry in state.hello["symbols"]:
        symbol = entry["symbol"]
        history.setdefault(symbol, []).append(state.close(symbol))
    if state.warming_up:
        return []
    # Buys queued behind yesterday's sells land first, with the
    # proceeds in cash (a sell never funds a same-reply buy).
    if pending_buys is not None:
        targets, pending_buys = pending_buys, None
        return buys(state, targets)
    exits = stop_loss_exits(state)
    if exits:
        return sells(state, exits)
    if batch["seq"] >= next_rebalance:
        next_rebalance = batch["seq"] + REBALANCE_EVERY
        targets = ranked(state)
        want = [symbol for _, _, symbol in targets]
        leaving = [s for s in state.positions if s not in want]
        if leaving:
            pending_buys = targets
            return sells(state, leaving)
        return buys(state, targets)
    return guardrail_top_up(state)


if __name__ == "__main__":
    makefun_bars.run(on_batch, on_hello=on_hello)
