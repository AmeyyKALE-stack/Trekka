import sys
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

# --------------------------------------------------
# PROJECT SETUP
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recommender import TrekkaRecommender
from image_utils import show_image  # product images with automatic fallback

DB_PATH = ROOT / "data" / "trekka_events.db"
SUBSTITUTES_PATH = ROOT / "data" / "reference" / "image_substitutes.csv"

st.set_page_config(
    page_title="Trekka | Your Shopping Journey",
    page_icon="🛍️",
    layout="wide"
)

# --------------------------------------------------
# DATABASE
# --------------------------------------------------

def initialize_database():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                user_id INTEGER,
                product_id INTEGER,
                event_type TEXT,
                search_query TEXT
            )
        """)

        conn.commit()


def record_event(user_id, product_id, event_type, query=""):

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute(
            """
            INSERT INTO events
            (timestamp, user_id, product_id, event_type, search_query)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                int(user_id),
                int(product_id),
                event_type,
                query
            )
        )

        conn.commit()


def get_user_events(user_id):

    with sqlite3.connect(DB_PATH) as conn:

        return pd.read_sql_query(
            """
            SELECT timestamp, product_id, event_type, search_query
            FROM events
            WHERE user_id = ?
            ORDER BY event_id DESC
            """,
            conn,
            params=(int(user_id),)
        )


initialize_database()


# --------------------------------------------------
# LOAD RECOMMENDATION ENGINE
# --------------------------------------------------

@st.cache_resource
def load_engine():

    return TrekkaRecommender(ROOT)


try:
    engine = load_engine()

except Exception as e:
    st.error(f"Unable to load Trekka model: {e}")
    st.stop()


@st.cache_data
def load_image_substitutes():
    """Product IDs whose picture shows a similar model, not the exact catalogue product."""

    try:
        subs = pd.read_csv(SUBSTITUTES_PATH, dtype=str)
        return set(subs["product_id"].astype(int))
    except Exception:
        return set()


image_substitutes = load_image_substitutes()


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>

.main-title {
    font-size: 42px;
    font-weight: 800;
    letter-spacing: 2px;
}

.tagline {
    font-size: 16px;
    color: #8b93a7;
    margin-top: -12px;
}

.product-card {
    background: #202633;
    padding: 15px;
    border-radius: 14px;
    border: 1px solid #343d4b;
}

.metric-label {
    color: #9ca3af;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown("# 🛍️ Trekka")
st.sidebar.caption("Tracking Your Shopping Journey")

page = st.sidebar.radio(
    "Navigation",
    [
        "Discover",
        "For You",
        "My Activity"
    ]
)

st.sidebar.divider()

users = sorted(
    engine.interactions["user_id"].unique().tolist()
)

user_id = st.sidebar.selectbox(
    "Select User Profile",
    users,
    index=0
)

user_profile = engine.interactions[
    engine.interactions["user_id"] == user_id
].iloc[0]

st.sidebar.markdown("### Your Profile")
st.sidebar.write(f"User ID: {user_id}")
st.sidebar.write(f"Age: {user_profile['age']}")
st.sidebar.write(f"City: {user_profile['city']}")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">TREKKA 🛍️</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="tagline">Tracking Your Shopping Journey</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# DISCOVER PAGE
# --------------------------------------------------

def show_discover():

    st.subheader("Discover Products")
    st.write("Find products tailored to your interests.")

    with st.form("search_form"):

        query = st.text_input(
            "What are you looking for?",
            placeholder="Search headphones, smartphones, Nike shoes..."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            max_price = st.number_input(
                "Maximum Budget (₹)",
                min_value=0,
                max_value=100000,
                value=5000,
                step=500
            )

        with col2:
            categories = [
                "All"
            ] + sorted(
                engine.products["category"].unique().tolist()
            )

            category = st.selectbox(
                "Category",
                categories
            )

        with col3:
            brands = [
                "All"
            ] + sorted(
                engine.products["brand"].unique().tolist()
            )

            brand = st.selectbox(
                "Brand",
                brands
            )

        submitted = st.form_submit_button(
            "🔍 Search Products",
            use_container_width=True
        )

    if submitted:

        if not query.strip():
            st.warning("Enter a product to search.")
        else:

            with st.spinner("Finding personalized products..."):

                results = engine.recommend(
                    query=query,
                    user_id=user_id,
                    max_price=max_price if max_price > 0 else None,
                    category=category,
                    brand=brand,
                    top_n=10
                )

            st.session_state["results"] = results
            st.session_state["query"] = query

    if "results" in st.session_state:

        results = st.session_state["results"]
        current_query = st.session_state["query"]

        st.divider()

        st.subheader("Your Search Results")

        if results.empty:

            st.info(
                "No matching products found. "
                "Try another search or increase your budget."
            )

        else:

            st.success(
                f"{len(results)} personalized products found."
            )

            cols = st.columns(3)

            for i, (_, product) in enumerate(results.iterrows()):

                with cols[i % 3]:

                    with st.container(border=True):

                        # Shows the product photo, or the placeholder
                        # when the image link is blank or no longer works.
                        show_image(product.get("image_url", ""))

                        st.markdown(
                            f"**{product['product_name']}**"
                        )

                        st.caption(
                            f"{product['brand']} · "
                            f"{product['category']}"
                        )

                        st.markdown(
                            f"### ₹{float(product['price']):,.2f}"
                        )

                        st.progress(
                            float(product["purchase_probability"]),
                            text=(
                                "Model purchase probability: "
                                f"{product['purchase_probability']:.1%}"
                            )
                        )

                        st.caption(
                            f"Recommendation score: "
                            f"{product['final_score']:.3f}"
                        )

                        pid = int(product["product_id"])

                        if st.button(
                            "View Product",
                            key=f"view_{pid}",
                            use_container_width=True
                        ):

                            record_event(
                                user_id, pid, "view", current_query
                            )

                            st.session_state["selected_product"] = pid
                            st.rerun()

                        c1, c2 = st.columns(2)

                        with c1:

                            if st.button(
                                "♡ Wishlist",
                                key=f"wish_{pid}",
                                use_container_width=True
                            ):

                                record_event(
                                    user_id, pid, "wishlist", current_query
                                )

                                st.toast("Added to your wishlist!")

                        with c2:

                            if st.button(
                                "🛒 Add",
                                key=f"cart_{pid}",
                                use_container_width=True
                            ):

                                record_event(
                                    user_id, pid, "cart", current_query
                                )

                                st.toast("Added to your cart!")


# --------------------------------------------------
# PRODUCT DETAIL
# --------------------------------------------------

def show_product_details():

    pid = st.session_state.get("selected_product")

    if pid is None:
        return

    product = engine.products[
        engine.products["product_id"] == pid
    ]

    if product.empty:
        return

    product = product.iloc[0]

    st.divider()
    st.subheader("Product Details")

    c1, c2 = st.columns(2)

    with c1:

        show_image(product.get("image_url", ""))

        if int(pid) in image_substitutes:
            st.caption("Image shows a similar model.")

    with c2:

        st.markdown(f"## {product['product_name']}")
        st.write("Brand:", product["brand"])
        st.write("Category:", product["category"])
        st.write("Subcategory:", product["subcategory"])
        st.write(f"Price: ₹{float(product['price']):,.2f}")
        st.write(product["description"])

        url = str(product.get("product_url", "")).strip()

        if url.startswith(("http://", "https://")):
            st.link_button("Open Product Website", url)


# --------------------------------------------------
# FOR YOU PAGE
# --------------------------------------------------

def show_recommendations():

    st.subheader("✨ Recommended For You")

    user_history = engine.interactions[
        engine.interactions["user_id"] == user_id
    ]

    favourite_category = (
        user_history.groupby("category")["views"]
        .sum()
        .sort_values(ascending=False)
    )

    if favourite_category.empty:
        st.info("Browse some products to personalize recommendations.")
        return

    preferred_category = favourite_category.index[0]

    st.caption(
        f"Based on your browsing interests in {preferred_category}."
    )

    results = engine.recommend(
        query=preferred_category,
        user_id=user_id,
        top_n=10
    )

    if results.empty:
        st.info("No new recommendations available.")
        return

    for _, product in results.iterrows():

        c1, c2 = st.columns([1, 3])

        with c1:

            show_image(product.get("image_url", ""))

        with c2:

            st.markdown(f"**{product['product_name']}**")
            st.write(f"{product['brand']} · {product['category']}")
            st.write(f"₹{float(product['price']):,.2f}")

            st.progress(
                float(product["purchase_probability"]),
                text=f"Purchase probability: {product['purchase_probability']:.1%}"
            )

            pid = int(product["product_id"])

            if st.button(
                "View Product",
                key=f"for_you_{pid}"
            ):

                record_event(
                    user_id, pid, "view", "For You"
                )

                st.session_state["selected_product"] = pid
                st.rerun()

        st.divider()


# --------------------------------------------------
# ACTIVITY PAGE
# --------------------------------------------------

def show_activity():

    st.subheader("📊 My Shopping Journey")

    events = get_user_events(user_id)

    if events.empty:
        st.info("Your activity will appear here as you browse Trekka.")
        return

    c1, c2, c3 = st.columns(3)

    c1.metric("Products Viewed", (events["event_type"] == "view").sum())
    c2.metric("Wishlist Items", (events["event_type"] == "wishlist").sum())
    c3.metric("Cart Actions", (events["event_type"] == "cart").sum())

    events["product_id"] = events["product_id"].astype(int)

    events = events.merge(
        engine.products[
            ["product_id", "product_name", "brand", "price"]
        ],
        on="product_id",
        how="left"
    )

    st.subheader("Recent Activity")

    display_columns = [
        "timestamp",
        "product_name",
        "brand",
        "event_type",
        "price",
        "search_query"
    ]

    st.dataframe(
        events[display_columns],
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# PAGE ROUTING
# --------------------------------------------------

if page == "Discover":
    show_discover()
    show_product_details()

elif page == "For You":
    show_recommendations()
    show_product_details()

elif page == "My Activity":
    show_activity()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Trekka | Tracking Your Shopping Journey | "
    "Powered by CatBoost and Hybrid Recommendation"
)