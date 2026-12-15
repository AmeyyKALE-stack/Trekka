import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from catboost import CatBoostClassifier

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from src.database import Database
from src.personalization import build_profile, build_history_tables, normalize, with_price_bands


class TrekkaRecommender:

    def __init__(self, root, db_path=None):

        self.root = Path(root)
        self.db = Database(db_path or self.root / "data/trekka_events.db")
        self.db.initialize()
        self.data = self.root / "data" / "processed"
        self.ready = self.data / "model_ready"
        self.models = self.root / "models"

        # Load datasets
        self.products = pd.read_csv(self.data / "products.csv")
        self.interactions = pd.read_csv(
            self.data / "shopping_interactions.csv"
        )
        self.train = pd.read_csv(self.ready / "train.csv")

        # Load configuration
        with open(self.ready / "preprocessing_config.json") as f:
            self.config = json.load(f)

        self.features = self.config["feature_columns"]
        self.cat_features = self.config["categorical_features"]
        self.num_features = self.config["numerical_features"]
        self.numeric_medians = self.config["numeric_medians"]

        # Load CatBoost
        self.model = CatBoostClassifier()
        self.model.load_model(
            str(self.models / "catboost_model.cbm")
        )

        # Load history tables
        self.history = joblib.load(
            self.models / "history_feature_tables.joblib"
        )

        self.products["product_id"] = self.products["product_id"].astype(int)
        self.products["price"] = pd.to_numeric(self.products["price"])

        self.interactions["user_id"] = self.interactions["user_id"].astype(int)
        self.interactions["product_id"] = self.interactions["product_id"].astype(int)

        self.train["user_id"] = self.train["user_id"].astype(int)
        self.train["product_id"] = self.train["product_id"].astype(int)

        self.products = self.products.sort_values(
            "product_id"
        ).reset_index(drop=True)

        self.profile_products = with_price_bands(self.products)

        # Product text search
        text_columns = [
            "product_name", "brand", "category",
            "subcategory", "description", "search_keywords"
        ]

        for col in text_columns:
            self.products[col] = (
                self.products[col].fillna("").astype(str)
            )

        self.products["search_text"] = (
            self.products[text_columns].agg(" ".join, axis=1)
        )

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000
        )

        self.product_tfidf = self.vectorizer.fit_transform(
            self.products["search_text"]
        )

        self.item_ids = self.products["product_id"].tolist()

        self.item_to_idx = {
            pid: i for i, pid in enumerate(self.item_ids)
        }

        # Category pricing statistics
        self.category_stats = (
            self.products.groupby("category")["price"]
            .agg(
                category_median_price="median",
                q33=lambda x: x.quantile(1 / 3),
                q67=lambda x: x.quantile(2 / 3)
            )
        )

        self.default_price = self.history["default_price"]
        self.default_views = self.history["default_views"]

        # Existing training views
        self.view_lookup = {
            (int(uid), int(pid)): float(views)
            for uid, pid, views in zip(
                self.train["user_id"],
                self.train["product_id"],
                self.train["views"]
            )
        }

        # Collaborative filtering matrix
        purchase_data = self.train[
            self.train["target"] == 1
        ]

        self.users = sorted(
            self.train["user_id"].astype(str).unique()
        )

        self.user_to_idx = {
            uid: i for i, uid in enumerate(self.users)
        }

        purchase_data = purchase_data[
            purchase_data["product_id"].isin(self.item_to_idx)
        ]

        rows = purchase_data["user_id"].astype(str).map(
            self.user_to_idx
        ).to_numpy()

        cols = purchase_data["product_id"].map(
            self.item_to_idx
        ).to_numpy()

        self.purchase_matrix = csr_matrix(
            (
                np.ones(len(rows)),
                (rows, cols)
            ),
            shape=(len(self.users), len(self.item_ids))
        )

        self.item_similarity = cosine_similarity(
            self.purchase_matrix.T
        )

        print("Trekka recommendation engine initialized!")

    def candidate_features(self, user_id, candidates):

        user_id = int(user_id)

        profile = self.user_demographics(user_id)
        tables, live_views = self.inference_history()

        data = candidates[
            [
                "product_id", "product_name", "category",
                "subcategory", "brand", "price"
            ]
        ].copy()

        data["user_id"] = user_id
        data["age"] = int(profile["age"])
        data["gender"] = profile["gender"]
        data["city"] = profile["city"]

        data["views"] = [
            self.view_lookup.get((user_id, int(pid)), 0) + live_views.get((user_id, int(pid)), 0)
            for pid in data["product_id"]
        ]

        data["log_views"] = np.log1p(data["views"])
        data["log_price"] = np.log1p(data["price"])

        data["repeat_view_flag"] = (
            data["views"] > 1
        ).astype(int)

        data["age_group"] = pd.cut(
            data["age"],
            bins=[0, 17, 24, 34, 44, 54, 64, np.inf],
            labels=[
                "17_or_below", "18_24", "25_34",
                "35_44", "45_54", "55_64", "65_plus"
            ]
        ).astype("object").fillna("Unknown")

        data["category_median_price"] = (
            data["category"].map(
                self.category_stats["category_median_price"]
            ).fillna(self.default_price)
        )

        data["price_to_category_median"] = (
            data["price"] /
            data["category_median_price"].replace(0, np.nan)
        ).fillna(1)

        q33 = data["category"].map(self.category_stats["q33"])
        q67 = data["category"].map(self.category_stats["q67"])

        data["price_band"] = np.select(
            [
                data["price"] <= q33,
                data["price"] <= q67
            ],
            ["Budget", "Mid-range"],
            default="Premium"
        )

        # User history
        data = data.merge(
            tables["user_stats"],
            on="user_id",
            how="left",
            validate="many_to_one"
        )

        data = data.merge(
            tables["user_category_stats"],
            on=["user_id", "category"],
            how="left",
            validate="many_to_one"
        )

        data = data.merge(
            tables["user_brand_stats"],
            on=["user_id", "brand"],
            how="left",
            validate="many_to_one"
        )

        data = data.merge(
            tables["product_stats"],
            on="product_id",
            how="left",
            validate="many_to_one"
        )

        history_cols = [
            "user_history_interactions",
            "user_history_total_views",
            "user_history_unique_products",
            "user_history_price_sum",
            "user_category_interactions",
            "user_category_views",
            "user_brand_interactions",
            "user_brand_views",
            "product_history_interactions",
            "product_history_total_views"
        ]

        data[history_cols] = data[history_cols].fillna(0)

        count = data["user_history_interactions"].replace(0, np.nan)

        data["user_history_avg_price"] = (
            data["user_history_price_sum"] / count
        ).fillna(self.default_price)

        data["user_history_avg_views"] = (
            data["user_history_total_views"] / count
        ).fillna(self.default_views)

        data["user_category_interaction_share"] = (
            data["user_category_interactions"] /
            data["user_history_interactions"].replace(0, np.nan)
        ).fillna(0)

        data["user_category_view_share"] = (
            data["user_category_views"] /
            data["user_history_total_views"].replace(0, np.nan)
        ).fillna(0)

        data["user_brand_interaction_share"] = (
            data["user_brand_interactions"] /
            data["user_history_interactions"].replace(0, np.nan)
        ).fillna(0)

        data["user_brand_view_share"] = (
            data["user_brand_views"] /
            data["user_history_total_views"].replace(0, np.nan)
        ).fillna(0)

        data["product_history_avg_views"] = (
            data["product_history_total_views"] /
            data["product_history_interactions"].replace(0, np.nan)
        ).fillna(0)

        data = data.drop(
            columns=["user_history_price_sum"]
        )

        data = data.replace([np.inf, -np.inf], np.nan)

        for col in self.num_features:
            data[col] = data[col].fillna(
                self.numeric_medians.get(col, 0)
            )

        for col in self.cat_features:
            data[col] = (
                data[col].fillna("__MISSING__").astype(str)
            )

        return data[self.features]


    def user_demographics(self, user_id):
        stored = self.db.get_user_profile(user_id)
        if stored:
            return stored
        rows = self.interactions[self.interactions["user_id"] == int(user_id)]
        if not rows.empty:
            return rows.iloc[0].to_dict()
        return {"age": int(self.numeric_medians.get("age", 41)), "gender": "__MISSING__", "city": "__MISSING__"}

    def inference_history(self):
        """One row per observed user-product pair, with cumulative view counts.

        The training snapshot remains fixed. Only actual live views extend it;
        saves, purchases, search weights and labels never become model features.
        """
        live = pd.DataFrame(self.db.get_live_views())
        if live.empty:
            return self.history, {}
        base = self.train[["user_id", "product_id", "views"]]
        pairs = base.merge(live, on=["user_id", "product_id"], how="outer", suffixes=("_old", "_live"))
        pairs["views"] = pairs["views_old"].fillna(0) + pairs["views_live"].fillna(0)
        pairs = pairs[["user_id", "product_id", "views"]].merge(
            self.products[["product_id", "category", "brand", "price"]], on="product_id", how="inner")
        lookup = {(int(r.user_id), int(r.product_id)): float(r.views) for r in live.itertuples()}
        return build_history_tables(pairs), lookup

    def get_profile(self, user_id):
        events = self.db.get_user_events(user_id)
        matches = {}
        for event in events:
            query = event["search_query"]
            if event["event_type"] != "search" or query in matches:
                continue
            scores = cosine_similarity(self.vectorizer.transform([query]), self.product_tfidf).ravel()
            # Keep the ten strongest matches so broad searches don't add uniform noise.
            positions = np.argsort(-scores, kind="stable")[:10]
            positive = {self.item_ids[i]: float(scores[i]) for i in positions if scores[i] > 0}
            matches[query] = normalize(positive)
        return build_profile(user_id, self.interactions, self.profile_products, events, matches)

    def collaborative_scores(self, user_id, candidate_ids, profile=None):
        # Item co-purchase cosine is a neighbourhood signal from users who bought
        # the same items. Live interests also work for users absent from training.
        profile = profile or self.get_profile(user_id)
        vector = np.array([profile["items"].get(pid, 0) for pid in self.item_ids])
        scores = vector @ self.item_similarity
        return self._scale(np.array([scores[self.item_to_idx[pid]] for pid in candidate_ids]))

    @staticmethod
    def _scale(scores):
        return scores / scores.max() if scores.size and scores.max() > 0 else scores

    def content_scores(self, user_id, candidate_ids, profile=None):
        profile = profile or self.get_profile(user_id)
        weights = np.array([profile["items"].get(pid, 0) for pid in self.item_ids])
        if not weights.any():
            return np.zeros(len(candidate_ids))
        text = np.asarray(self.product_tfidf.T.dot(weights)).reshape(1, -1)
        positions = [self.item_to_idx[pid] for pid in candidate_ids]
        return cosine_similarity(self.product_tfidf[positions], text).ravel()

    def popular_scores(self, user_id, candidate_ids):
        demo = self.user_demographics(user_id)
        data = self.interactions
        age = int(demo["age"])
        # Match the age boundaries used by CatBoost.
        bins = [17, 24, 34, 44, 54, 64]
        age_groups = np.searchsorted(bins, data["age"].to_numpy(), side="left")
        age_group = np.searchsorted(bins, age, side="left")
        city = data[data["city"] == demo["city"]]
        cohort = data[(data["city"] == demo["city"]) & (age_groups == age_group)]
        if cohort.empty:
            cohort = city if not city.empty else data
        counts = (cohort.assign(strength=np.sqrt(cohort["views"].clip(lower=0)) + 8 * cohort["target"])
                  .groupby("product_id")["strength"].sum())
        scores = np.array([float(counts.get(pid, 0)) for pid in candidate_ids])
        reason = f"Popular in {demo['city']}" if not city.empty else "Popular with Trekka shoppers"
        return self._scale(scores), reason

    def excluded_products(self, user_id):
        old = self.interactions[
            (self.interactions["user_id"] == int(user_id)) & (self.interactions["target"] == 1)]
        state = self.db.get_saved_products(user_id)
        return set(old["product_id"]) | state["purchased"] | state["cart"]

    def _diverse(self, ranked, top_n):
        """Prefer at most two per brand/subcategory; relax only for sparse results."""
        chosen, deferred = [], []
        brands, subcategories = {}, {}
        for idx, row in ranked.iterrows():
            if brands.get(row["brand"], 0) >= 2 or subcategories.get(row["subcategory"], 0) >= 2:
                deferred.append(idx)
                continue
            chosen.append(idx)
            brands[row["brand"]] = brands.get(row["brand"], 0) + 1
            subcategories[row["subcategory"]] = subcategories.get(row["subcategory"], 0) + 1
            if len(chosen) >= top_n:
                break
        if len(chosen) < top_n:
            chosen += deferred[:top_n - len(chosen)]
        return ranked.loc[chosen].reset_index(drop=True)

    def _reason(self, product, profile, popular_reason):
        if profile["cold_start"]:
            return popular_reason
        position = self.item_to_idx[int(product["product_id"])]
        for event in profile["events"]:
            pid = event["product_id"]
            if event["event_type"] == "view" and pid in self.item_to_idx:
                source = self.products.iloc[self.item_to_idx[pid]]
                similarity = cosine_similarity(self.product_tfidf[position], self.product_tfidf[self.item_to_idx[pid]])[0, 0]
                if similarity > 0.12 or source["subcategory"] == product["subcategory"]:
                    return f"Because you viewed {source['product_name']}"
        affinity = profile["affinities"]["category"].get(product["category"], 0)
        if affinity > 0:
            return f"Based on your interest in {product['category']}"
        return "Shoppers with similar interests also liked this"

    def _rank(self, user_id, candidates, profile, query="", top_n=10, similar_to=None):
        if candidates.empty or top_n <= 0:
            return candidates.iloc[:0].copy()
        ids = candidates["product_id"].tolist()
        candidates = candidates.copy()
        candidates["purchase_probability"] = self.model.predict_proba(self.candidate_features(user_id, candidates))[:, 1]
        candidates["collaborative_score"] = self.collaborative_scores(user_id, ids, profile)
        candidates["content_score"] = self.content_scores(user_id, ids, profile)
        popular, popular_reason = self.popular_scores(user_id, ids)
        affinity = np.zeros(len(candidates))
        for column, weight in (("category", .45), ("subcategory", .25), ("brand", .2), ("price_band", .1)):
            values = self.profile_products.set_index("product_id")[column]
            mapped = [profile["affinities"][column].get(values.loc[pid], 0) for pid in ids]
            affinity += weight * np.asarray(mapped)
        candidates["affinity_score"] = self._scale(affinity)
        if profile["cold_start"]:
            score = .8 * popular + .2 * candidates["purchase_probability"].to_numpy()
        else:
            score = (.40 * candidates["affinity_score"] + .25 * self._scale(candidates["content_score"].to_numpy())
                     + .15 * candidates["collaborative_score"] + .20 * candidates["purchase_probability"])
        if query:
            score = .55 * self._scale(candidates["search_score"].to_numpy()) + .45 * score
        if similar_to is not None:
            positions = [self.item_to_idx[pid] for pid in ids]
            similarity = cosine_similarity(self.product_tfidf[positions],
                                            self.product_tfidf[self.item_to_idx[similar_to]]).ravel()
            score = .8 * similarity + .2 * score
        candidates["final_score"] = score
        candidates["reason"] = [self._reason(row, profile, popular_reason) for _, row in candidates.iterrows()]
        if similar_to is not None:
            name = self.products.iloc[self.item_to_idx[similar_to]]["product_name"]
            candidates["reason"] = f"Similar to {name}"
        ranked = candidates.sort_values(["final_score", "product_id"], ascending=[False, True], kind="stable")
        return self._diverse(ranked, top_n)

    def recommend(self, query, user_id, max_price=None, category=None, brand=None, top_n=10):
        query = str(query or "").strip()
        candidates = self.products[~self.products["product_id"].isin(self.excluded_products(user_id))].copy()
        if query:
            relevance = cosine_similarity(self.vectorizer.transform([query]), self.product_tfidf).ravel()
            candidates["search_score"] = [relevance[self.item_to_idx[pid]] for pid in candidates["product_id"]]
            candidates = candidates[candidates["search_score"] > 0].copy()
        else:
            candidates["search_score"] = 0.0
        if max_price is not None:
            candidates = candidates[candidates["price"] <= max_price]
        if category and category != "All":
            candidates = candidates[candidates["category"] == category]
        if brand and brand != "All":
            candidates = candidates[candidates["brand"] == brand]
        # Only 500 catalogue items: score all eligible candidates to avoid losing
        # a fresh interest during candidate retrieval.
        return self._rank(user_id, candidates, self.get_profile(user_id), query, top_n)

    def similar_products(self, user_id, product_id, top_n=6):
        if product_id not in self.item_to_idx:
            return self.products.iloc[:0].copy()
        excluded = self.excluded_products(user_id) | {product_id}
        candidates = self.products[~self.products["product_id"].isin(excluded)].copy()
        positions = [self.item_to_idx[pid] for pid in candidates["product_id"]]
        similarities = cosine_similarity(
            self.product_tfidf[positions], self.product_tfidf[self.item_to_idx[product_id]]).ravel()
        candidates = candidates[similarities > 0].copy()
        return self._rank(user_id, candidates, self.get_profile(user_id), top_n=top_n, similar_to=product_id)
