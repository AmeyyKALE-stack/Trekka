"""Ranking affinities and training-compatible history aggregates."""
from collections import defaultdict
from datetime import datetime, timezone
import numpy as np
import pandas as pd

EVENT_WEIGHTS = {"view": 1.0, "wishlist": 3.0, "cart": 5.0, "purchase": 8.0, "search": 2.0}


def recency_decay(timestamp, now=None, half_life_days=14):
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    then = pd.Timestamp(timestamp)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    then = then.tz_localize("UTC") if then.tzinfo is None else then.tz_convert("UTC")
    days = max(0.0, (now - then).total_seconds() / 86400)
    return 0.5 ** (days / half_life_days)


def normalize(values):
    total = sum(values.values())
    return {key: value / total for key, value in values.items()} if total else {}


def with_price_bands(products):
    result = products.copy()
    grouped = result.groupby("category")["price"]
    low, high = grouped.transform(lambda x: x.quantile(1/3)), grouped.transform(lambda x: x.quantile(2/3))
    result["price_band"] = np.select(
        [result["price"] <= low, result["price"] <= high], ["Budget", "Mid-range"], default="Premium")
    return result


def build_profile(user_id, interactions, products, events, search_matches=None, now=None):
    """Normalize each source so many old CSV rows cannot bury fresh intent.

    Only active saves contribute; removing an item removes its saved-item boost.
    Observed views remain history. Search text is distributed over matching items.
    """
    known = set(products["product_id"])
    historical = defaultdict(float)
    rows = interactions[interactions["user_id"] == int(user_id)]
    for row in rows.itertuples():
        if row.product_id in known:
            historical[int(row.product_id)] += np.sqrt(max(0, row.views)) + 8 * int(row.target == 1)
    live = defaultdict(float)
    latest = {}
    for event in sorted(events, key=lambda e: (e["timestamp"], e["event_id"])):
        kind, pid = event["event_type"], event["product_id"]
        if kind in ("wishlist", "cart", "remove_wishlist", "remove_cart"):
            group = kind.removeprefix("remove_")
            latest[(pid, group)] = event if not kind.startswith("remove_") else None
        elif kind == "purchase":
            latest[(pid, "wishlist")] = None
            latest[(pid, "cart")] = None
            latest[(pid, "purchase")] = event
        elif kind == "view" and pid in known:
            live[pid] += recency_decay(event["timestamp"], now)
        elif kind == "search":
            matches = (search_matches or {}).get(event["search_query"], {})
            for match_id, share in matches.items():
                live[match_id] += 2 * recency_decay(event["timestamp"], now) * share
    for (pid, kind), event in latest.items():
        if event and pid in known:
            live[pid] += EVENT_WEIGHTS[kind] * recency_decay(event["timestamp"], now)
    # A single new view has influence; several deliberate saves can dominate old interests.
    live_share = min(0.75, sum(live.values()) / (sum(live.values()) + 3)) if live else 0
    if not historical and live:
        live_share = 1.0
    weights = defaultdict(float)
    for pid, value in normalize(historical).items():
        weights[pid] += (1 - live_share) * value
    for pid, value in normalize(live).items():
        weights[pid] += live_share * value
    affinities = {}
    for column in ("category", "subcategory", "brand", "price_band"):
        totals = defaultdict(float)
        for row in products.itertuples():
            totals[getattr(row, column)] += weights.get(row.product_id, 0)
        affinities[column] = dict(totals)
    return {"items": dict(weights), "affinities": affinities,
            "cold_start": not bool(weights), "live_share": live_share,
            "events": events}


def build_history_tables(history):
    """Exactly the aggregation definitions in notebook 03; no target column."""
    return {
        "user_stats": history.groupby("user_id").agg(
            user_history_interactions=("product_id", "size"),
            user_history_total_views=("views", "sum"),
            user_history_unique_products=("product_id", "nunique"),
            user_history_price_sum=("price", "sum")).reset_index(),
        "user_category_stats": history.groupby(["user_id", "category"]).agg(
            user_category_interactions=("product_id", "size"),
            user_category_views=("views", "sum")).reset_index(),
        "user_brand_stats": history.groupby(["user_id", "brand"]).agg(
            user_brand_interactions=("product_id", "size"),
            user_brand_views=("views", "sum")).reset_index(),
        "product_stats": history.groupby("product_id").agg(
            product_history_interactions=("user_id", "size"),
            product_history_total_views=("views", "sum")).reset_index(),
    }
