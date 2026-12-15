import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from catboost import CatBoostClassifier

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix


class TrekkaRecommender:

    def __init__(self, root):

        self.root = Path(root)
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

        profile = self.interactions[
            self.interactions["user_id"] == user_id
        ]

        if profile.empty:
            raise ValueError("User not found.")

        profile = profile.iloc[0]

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
            self.view_lookup.get((user_id, int(pid)), 0)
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
            self.history["user_stats"],
            on="user_id",
            how="left",
            validate="many_to_one"
        )

        data = data.merge(
            self.history["user_category_stats"],
            on=["user_id", "category"],
            how="left",
            validate="many_to_one"
        )

        data = data.merge(
            self.history["user_brand_stats"],
            on=["user_id", "brand"],
            how="left",
            validate="many_to_one"
        )

        data = data.merge(
            self.history["product_stats"],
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

    def collaborative_scores(self, user_id, candidate_ids):

        uid = str(user_id)

        if uid not in self.user_to_idx:
            return np.zeros(len(candidate_ids))

        user_vector = self.purchase_matrix[
            self.user_to_idx[uid]
        ]

        all_scores = np.asarray(
            user_vector.dot(self.item_similarity)
        ).ravel()

        scores = np.array([
            all_scores[self.item_to_idx[pid]]
            for pid in candidate_ids
        ])

        if scores.max() > 0:
            scores = scores / scores.max()

        return scores

    def content_scores(self, user_id, candidate_ids):

        purchases = self.train[
            (self.train["user_id"] == int(user_id)) &
            (self.train["target"] == 1)
        ]["product_id"].astype(int).tolist()

        positions = [
            self.item_to_idx[pid]
            for pid in purchases
            if pid in self.item_to_idx
        ]

        if not positions:
            return np.zeros(len(candidate_ids))

        user_profile = self.product_tfidf[
            positions
        ].mean(axis=0)

        candidate_positions = [
            self.item_to_idx[pid]
            for pid in candidate_ids
        ]

        scores = cosine_similarity(
            self.product_tfidf[candidate_positions],
            np.asarray(user_profile)
        ).ravel()

        return scores

    def recommend(
        self,
        query,
        user_id,
        max_price=None,
        category=None,
        brand=None,
        top_n=10
    ):

        query = query.strip()

        if not query:
            return pd.DataFrame()

        query_vector = self.vectorizer.transform([query])

        relevance = cosine_similarity(
            query_vector,
            self.product_tfidf
        ).ravel()

        candidates = self.products.copy()
        candidates["search_score"] = relevance

        candidates = candidates[
            candidates["search_score"] > 0
        ].copy()

        if max_price is not None:
            candidates = candidates[
                candidates["price"] <= max_price
            ]

        if category and category != "All":
            candidates = candidates[
                candidates["category"] == category
            ]

        if brand and brand != "All":
            candidates = candidates[
                candidates["brand"] == brand
            ]

        if candidates.empty:
            return pd.DataFrame()

        # Exclude products already purchased
        purchased = set(
            self.interactions[
                (self.interactions["user_id"] == int(user_id)) &
                (self.interactions["target"] == 1)
            ]["product_id"].astype(int)
        )

        candidates = candidates[
            ~candidates["product_id"].isin(purchased)
        ].copy()

        if candidates.empty:
            return pd.DataFrame()

        candidates = candidates.sort_values(
            "search_score",
            ascending=False
        ).head(100).copy()

        ids = candidates["product_id"].tolist()

        # CatBoost prediction
        X = self.candidate_features(
            user_id, candidates
        )

        candidates["purchase_probability"] = (
            self.model.predict_proba(X)[:, 1]
        )

        # Personalized scores
        candidates["collaborative_score"] = (
            self.collaborative_scores(user_id, ids)
        )

        candidates["content_score"] = (
            self.content_scores(user_id, ids)
        )

        # Hybrid ranking
        candidates["final_score"] = (
            0.30 * candidates["search_score"]
            + 0.40 * candidates["purchase_probability"]
            + 0.20 * candidates["collaborative_score"]
            + 0.10 * candidates["content_score"]
        )

        return candidates.sort_values(
            "final_score",
            ascending=False
        ).head(top_n).reset_index(drop=True)