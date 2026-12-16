"""Pure preflight arithmetic. No account access or permission to submit."""

from decimal import Decimal
from time import time_ns


def _positive(value):
    price = Decimal(str(value))
    if not price.is_finite() or price <= 0:
        raise ValueError("expected finite positive input")
    return price


def check_order(
    side,
    kind,
    *,
    entry,
    stop,
    budget,
    fee,
    tick=None,
    bid=None,
    ask=None,
    observed_ms=None,
    max_age_ms=None,
    target=None,
    single=True,
):
    """Use a single aligned limit or an indicative market reference, never a mark as book."""
    if side not in ("LONG", "SHORT") or kind not in ("LIMIT", "MARKET"):
        raise ValueError("unsupported side or order type")
    price, protection, cap = map(_positive, (entry, stop, budget))
    rate = Decimal(str(fee))
    if not rate.is_finite() or not 0 <= rate < 1:
        raise ValueError("invalid fee per side")
    sign = 1 if side == "LONG" else -1
    loss = sign * (price - protection)
    if loss <= 0:
        raise ValueError("stop on wrong side")
    fees = (price + protection) * rate
    result = {
        "risk_per_unit": str(loss),
        "fee_to_stop": str(fees),
        "risk_fraction": str(loss / price),
        "budget_qty_before_rounding": str(cap / (loss + fees)),
        "book": "unknown",
        "fill": "unverified",
    }
    if target is not None:
        goal = _positive(target)
        gain = sign * (goal - price)
        if gain <= 0:
            raise ValueError("target on wrong side")
        result["net_r_estimate"] = str((gain - (price + goal) * rate) / (loss + fees))
    if not single:
        return {"book": "requires_leg_review", "fill": "unverified"}
    if kind == "MARKET":
        result["book"] = "market_reference_only"
    elif tick is None or price % _positive(tick):
        result["book"] = "verify_aligned_price"
    elif None not in (bid, ask, observed_ms, max_age_ms):
        buy, sell = _positive(bid), _positive(ask)
        age = time_ns() // 1_000_000 - observed_ms
        if buy < sell and 0 <= age <= max_age_ms:
            crosses = price >= sell if sign == 1 else price <= buy
            result["book"] = "marketable" if crosses else "resting_at_snapshot"
    return result
