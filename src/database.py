"""SQLite persistence boundary. Keep SQL and connection handling in this module."""
import csv
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "data" / "trekka_events.db"
EVENT_TYPES = {"search", "view", "wishlist", "cart", "remove_wishlist", "remove_cart", "purchase"}
SOURCES = {"discover", "for_you", "dashboard"}


def utc_timestamp(value=None):
    value = value or datetime.now(timezone.utc)
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


class Database:
    """One short-lived connection per public operation; no shared connection."""

    def __init__(self, path=DEFAULT_PATH):
        self.path = Path(path)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                age INTEGER NOT NULL, gender TEXT NOT NULL, city TEXT NOT NULL,
                created_at TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL, user_id INTEGER NOT NULL,
                product_id INTEGER, event_type TEXT NOT NULL,
                search_query TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'discover')""")
            # Additive migration preserves events written by the original app.
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(events)")}
            if "source" not in columns:
                conn.execute("ALTER TABLE events ADD COLUMN source TEXT NOT NULL DEFAULT 'discover'")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_user_time ON events(user_id, timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_user_product ON events(user_id, product_id)")
            conn.execute("CREATE TABLE IF NOT EXISTS seed_state (name TEXT PRIMARY KEY)")

    def seed_users(self, csv_path=None, only_if_needed=False):
        csv_path = Path(csv_path or ROOT / "data/processed/shopping_interactions.csv")
        with self._connect() as conn:
            if only_if_needed and conn.execute(
                "SELECT 1 FROM seed_state WHERE name=?", ("historical_users",)
            ).fetchone():
                return 0
            users = {}
            with csv_path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    uid = int(row["user_id"])
                    users.setdefault(uid, (uid, int(row["age"]), row["gender"], row["city"], utc_timestamp()))
            before = conn.total_changes
            conn.executemany(
                "INSERT OR IGNORE INTO users(user_id, age, gender, city, created_at) VALUES (?, ?, ?, ?, ?)",
                users.values(),
            )
            inserted = conn.total_changes - before
            conn.execute("INSERT OR IGNORE INTO seed_state(name) VALUES (?)", ("historical_users",))
            return inserted

    def list_users(self):
        with self._connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM users ORDER BY user_id")]

    def get_user_profile(self, user_id):
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id=?", (int(user_id),)).fetchone()
            return dict(row) if row else None

    def create_user(self, age, gender, city):
        if not 1 <= int(age) <= 120 or not str(gender).strip() or not str(city).strip():
            raise ValueError("Enter an age from 1 to 120, a gender and a city.")
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO users(age, gender, city, created_at) VALUES (?, ?, ?, ?)",
                (int(age), str(gender).strip(), str(city).strip(), utc_timestamp()),
            )
            return cursor.lastrowid

    def record_event(self, user_id, product_id, event_type, search_query="", source="discover", timestamp=None):
        if event_type not in EVENT_TYPES or source not in SOURCES:
            raise ValueError("Unsupported event type or source.")
        if event_type != "search" and product_id is None:
            raise ValueError("Product actions require a product ID.")
        with self._connect() as conn:
            if not conn.execute("SELECT 1 FROM users WHERE user_id=?", (int(user_id),)).fetchone():
                raise ValueError("Unknown user. Create a profile first.")
            cursor = conn.execute(
                """INSERT INTO events(timestamp, user_id, product_id, event_type, search_query, source)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (utc_timestamp(timestamp), int(user_id), int(product_id) if product_id is not None else None,
                 event_type, str(search_query or ""), source),
            )
            return cursor.lastrowid

    def get_user_events(self, user_id, limit=None):
        sql = "SELECT * FROM events WHERE user_id=? ORDER BY timestamp DESC, event_id DESC"
        params = [int(user_id)]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(0, int(limit)))
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, params)]

    def get_recent_products(self, user_id, limit=6):
        events = self.get_user_events(user_id)
        ids = dict.fromkeys(e["product_id"] for e in events if e["event_type"] == "view")
        return list(ids)[:max(0, int(limit))]

    @staticmethod
    def _saved_state(events):
        state = {"wishlist": set(), "cart": set(), "purchased": set()}
        for event in sorted(events, key=lambda e: (e["timestamp"], e["event_id"])):
            pid, kind = event["product_id"], event["event_type"]
            if kind in ("wishlist", "cart") and pid not in state["purchased"]:
                state[kind].add(pid)
            elif kind.startswith("remove_"):
                state[kind.removeprefix("remove_")].discard(pid)
            elif kind == "purchase":
                state["purchased"].add(pid)
                state["wishlist"].discard(pid)
                state["cart"].discard(pid)
        return state

    def get_saved_products(self, user_id):
        return self._saved_state(self.get_user_events(user_id))

    def checkout(self, user_id, source="dashboard"):
        if source not in SOURCES:
            raise ValueError("Unsupported source.")
        with self._connect() as conn:
            # Serialize with concurrent cart writes; a repeated checkout cannot duplicate purchases.
            conn.execute("BEGIN IMMEDIATE")
            events = [dict(r) for r in conn.execute("SELECT * FROM events WHERE user_id=?", (int(user_id),))]
            cart = self._saved_state(events)["cart"]
            conn.executemany(
                """INSERT INTO events(timestamp, user_id, product_id, event_type, search_query, source)
                   VALUES (?, ?, ?, 'purchase', '', ?)""",
                [(utc_timestamp(), int(user_id), pid, source) for pid in sorted(cart)],
            )
            return len(cart)

    def get_live_views(self):
        """Unweighted observed views only; ranking weights never enter CatBoost features."""
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(
                """SELECT user_id, product_id, COUNT(*) AS views FROM events
                   WHERE event_type='view' GROUP BY user_id, product_id"""
            )]

    def clear_user_history(self, user_id):
        with self._connect() as conn:
            conn.execute("DELETE FROM events WHERE user_id=?", (int(user_id),))
