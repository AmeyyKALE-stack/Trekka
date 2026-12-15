"""Small presentation metrics computed from the selected user's saved events."""
from datetime import datetime, timezone
import pandas as pd


def activity_series(events, period="Weekly", now=None):
    """Count actions and views by local calendar date; include days with no actions."""
    current = pd.Timestamp(now or datetime.now(timezone.utc))
    current = current.tz_localize("UTC") if current.tzinfo is None else current
    end = current.tz_convert("Asia/Kolkata").normalize()
    dates = pd.date_range(end=end, periods=7 if period == "Weekly" else 30, freq="D")
    rows = pd.DataFrame(events)
    counts = pd.Series(0, index=dates, dtype=int)
    views = counts.copy()
    if not rows.empty:
        stamps = pd.to_datetime(rows["timestamp"], utc=True, errors="coerce").dt.tz_convert("Asia/Kolkata").dt.normalize()
        counts = stamps.value_counts().reindex(dates, fill_value=0).astype(int)
        views = stamps[rows["event_type"] == "view"].value_counts().reindex(dates, fill_value=0).astype(int)
    return [{"date": date.strftime("%Y-%m-%d"), "label": date.strftime("%a") if period == "Weekly" else date.strftime("%d"),
             "actions": int(counts.loc[date]), "views": int(views.loc[date])} for date in dates]


def shopping_totals(events, products, state):
    """Use catalogue prices for the project's simulated checkout totals."""
    prices = products.set_index("product_id")["price"].to_dict()
    purchases = [e for e in events if e["event_type"] == "purchase"]
    return {
        "spending": sum(float(prices.get(e["product_id"], 0)) for e in purchases),
        "purchases": len(purchases),
        "cart_value": sum(float(prices.get(pid, 0)) for pid in state["cart"]),
        "cart_count": len(state["cart"]),
        "wishlist_count": len(state["wishlist"]),
    }
