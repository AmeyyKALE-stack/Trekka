import sys
import os
from pathlib import Path
from html import escape

import pandas as pd
import streamlit as st

# --------------------------------------------------
# PROJECT SETUP
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recommender import TrekkaRecommender
from src.database import Database
from src.dashboard_metrics import activity_series, shopping_totals
from image_utils import show_image  # product images with automatic fallback

DB_PATH = Path(os.environ.get("TREKKA_DB_PATH", ROOT / "data" / "trekka_events.db"))
SUBSTITUTES_PATH = ROOT / "data" / "reference" / "image_substitutes.csv"

st.set_page_config(
    page_title="Trekka | Your Shopping Journey",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# DATABASE
# --------------------------------------------------

@st.cache_resource
def load_database(path):
    database = Database(path)
    database.initialize()
    database.seed_users(only_if_needed=True)
    return database


db = load_database(str(DB_PATH))


# --------------------------------------------------
# LOAD RECOMMENDATION ENGINE
# --------------------------------------------------

@st.cache_resource
def load_engine(path):

    return TrekkaRecommender(ROOT, db_path=path)


try:
    engine = load_engine(str(DB_PATH))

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

st.markdown("<style>" + (ROOT / "app/assets/dashboard.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

# The original route values remain stable; labels follow the supplied design.
st.sidebar.image(str(ROOT / "app/assets/trekka-logo.png"), width="stretch")
nav_labels = {
    "For You": ":material/grid_view:  Dashboard",
    "Discover": ":material/explore:  Discover",
    "My Activity": ":material/monitoring:  Activity",
    "Cart": ":material/shopping_cart:  Cart",
}
page = st.sidebar.radio("Navigation", list(nav_labels), format_func=nav_labels.get,
                        label_visibility="collapsed")

with st.sidebar.container(key="profile_panel"):
    st.markdown('<div class="profile-panel-heading">CREATE PROFILE <span aria-hidden="true">&#9825;</span></div>',
                unsafe_allow_html=True)
    with st.form("signup", border=False):
        new_age = st.number_input("Age", min_value=1, max_value=120, value=25)
        new_gender = st.selectbox("Gender", sorted(engine.interactions["gender"].dropna().unique().tolist()) + ["Prefer not to say"])
        new_city = st.text_input("City", placeholder="e.g. Pune")
        signed_up = st.form_submit_button("Create profile", use_container_width=True)
    if signed_up:
        try:
            fresh_id = db.create_user(new_age, new_gender, new_city)
            st.session_state["profile_choice"] = fresh_id
            st.rerun()
        except ValueError as error:
            st.error(str(error))

users = [u["user_id"] for u in db.list_users()]
if not users:
    st.info("Create a profile to start shopping.")
    st.stop()
with st.sidebar.container(key="profile_details"):
    user_id = st.selectbox("Select User Profile", users, key="profile_choice")
user_profile = db.get_user_profile(user_id)
st.sidebar.caption(f"Profile {user_id}  |  {user_profile['city']}  |  Age {user_profile['age']}")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

with st.container(key="svg_filters"):
    st.markdown('<svg width="0" height="0" aria-hidden="true"><defs>'
                '<filter id="trekka-studio-background" color-interpolation-filters="sRGB">'
                '<feColorMatrix type="matrix" values="1 0 0 0 0 0 1 0 0 0 0 0 1 0 0 -3 -3 -3 0 9" result="keyed"/>'
                '<feComposite in="keyed" in2="SourceGraphic" operator="in"/>'
                '</filter></defs></svg>', unsafe_allow_html=True)


with st.container(key="topbar", horizontal=True, horizontal_alignment="right", gap="small"):
    with st.popover("Notifications", icon=":material/notifications:"):
        events_count = len(db.get_user_events(user_id))
        st.write("Your shopping journey")
        st.caption(f"{events_count} saved actions for this profile.")
        st.caption("Views and saves keep your recommendations up to date.")
    with st.popover("Your profile", icon=":material/account_circle:"):
        st.write(f"Profile {user_id}")
        st.caption(f"{user_profile['city']} | Age {user_profile['age']}")
        st.caption("Switch profiles or create a new one in the sidebar.")


# --------------------------------------------------
# DISCOVER PAGE
# --------------------------------------------------

def handle_action(pid, event_type, source, query=""):
    db.record_event(user_id, pid, event_type, query, source)
    if event_type == "view":
        st.session_state[f"selected_product_{user_id}"] = pid


def products_by_ids(ids):
    # Preserve recency order, and tolerate references to missing catalogue entries.
    indexed = engine.products.set_index("product_id", drop=False)
    return indexed.loc[[pid for pid in ids if pid in indexed.index]].reset_index(drop=True)


def render_products(products, section, source="dashboard", query="", saved_kind=None):
    if products.empty:
        st.caption("No products here yet.")
        return
    saved = db.get_saved_products(user_id)
    for start in range(0, len(products), 3):
        columns = st.columns(3, gap="small")
        for i, (_, product) in enumerate(products.iloc[start:start + 3].iterrows()):
            pid = int(product["product_id"])
            prefix = f"{user_id}_{section}_{pid}"
            with columns[i]:
                with st.container(key=f"product_card_{prefix}"):
                    # Display studio headphone photos against the dark card while
                    # keeping their original source pixels and catalogue URL intact.
                    photo_style = "headphones" if "headphone" in str(product["subcategory"]).lower() else "standard"
                    with st.container(key=f"product_photo_{photo_style}_{prefix}"):
                        show_image(product.get("image_url", ""))
                    name = escape(str(product["product_name"]))
                    brand = escape(str(product["brand"]))
                    category = escape(str(product["category"]))
                    reason = escape(str(product.get("reason", "")))
                    if "purchase_probability" in product:
                        probability = max(0.0, min(1.0, float(product["purchase_probability"])))
                        match = (f'<div class="match-label"><span>Purchase probability</span>'
                                 f'<span>{probability:.1%}</span></div>'
                                 f'<div class="match-track"><div class="match-fill" style="width:{probability * 100:.2f}%"></div></div>')
                    else:
                        match = '<div class="match-label">IN YOUR SHOPPING JOURNEY</div>'
                    st.markdown(
                        f'<div class="product-info"><div class="product-name" title="{name}">{name}</div>'
                        f'<div class="product-meta">{brand} | {category}</div>{match}'
                        f'<div class="product-reason" title="{reason}">{reason}</div></div>',
                        unsafe_allow_html=True)
                    price, view = st.columns([1.1, 1], gap="small")
                    price.markdown(f'<div class="product-price">&#8377;{float(product["price"]):,.2f}</div>', unsafe_allow_html=True)
                    view.button("View", key=f"{prefix}_view", on_click=handle_action,
                                args=(pid, "view", source, query), use_container_width=True)
                    if pid in image_substitutes:
                        st.caption("Image shows a similar model.")
                    if saved_kind:
                        st.button(f"Remove from {saved_kind}", key=f"{prefix}_remove",
                                  on_click=handle_action, args=(pid, f"remove_{saved_kind}", source),
                                  use_container_width=True)
                    else:
                        left, right = st.columns([1, 1.5], gap="small")
                        left.button("Wishlist", key=f"{prefix}_wish", on_click=handle_action,
                                    args=(pid, "wishlist", source, query), use_container_width=True,
                                    disabled=pid in saved["wishlist"] or pid in saved["purchased"])
                        right.button("Add to cart", key=f"{prefix}_cart", on_click=handle_action,
                                     args=(pid, "cart", source, query), use_container_width=True,
                                     disabled=pid in saved["cart"] or pid in saved["purchased"])


def show_discover():
    st.subheader("Discover Products")
    st.write("Find products tailored to your interests.")
    with st.form(f"search_form_{user_id}"):
        query = st.text_input("What are you looking for?", placeholder="Search headphones, smartphones, Nike shoes...")
        col1, col2, col3 = st.columns(3)
        max_price = col1.number_input("Maximum Budget (\u20b9)", min_value=0, value=5000, step=500)
        category = col2.selectbox("Category", ["All"] + sorted(engine.products["category"].unique().tolist()))
        brand = col3.selectbox("Brand", ["All"] + sorted(engine.products["brand"].unique().tolist()))
        submitted = st.form_submit_button("Search Products", use_container_width=True)
    key = f"search_args_{user_id}"
    if submitted:
        db.record_event(user_id, None, "search", query, "discover")
        st.session_state[key] = dict(query=query, max_price=max_price or None, category=category, brand=brand)
    if key in st.session_state:
        args = st.session_state[key]
        results = engine.recommend(user_id=user_id, top_n=10, **args)
        st.subheader("Your Search Results")
        if results.empty:
            st.info("No matching products found. Try another search or increase your budget.")
        else:
            render_products(results, "discover", source="discover", query=args["query"])


# --------------------------------------------------
# PRODUCT DETAIL
# --------------------------------------------------

def show_product_details():

    pid = st.session_state.get(f"selected_product_{user_id}")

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

def change_recent_page(key, direction, pages):
    st.session_state[key] = (st.session_state.get(key, 0) + direction) % max(1, pages)


def show_saved_items():
    state = db.get_saved_products(user_id)
    st.subheader("Wishlist")
    render_products(products_by_ids(sorted(state["wishlist"])), "wishlist", saved_kind="wishlist")
    st.subheader("Cart")
    render_products(products_by_ids(sorted(state["cart"])), "cart", saved_kind="cart")
    if st.button("Checkout", disabled=not state["cart"], key=f"checkout_{user_id}", type="primary"):
        count = db.checkout(user_id)
        st.session_state[f"checkout_message_{user_id}"] = f"Purchased {count} item(s)."
        st.rerun()
    message = st.session_state.pop(f"checkout_message_{user_id}", None)
    if message:
        st.success(message)


def show_recommendations():
    st.markdown('<div class="dashboard-eyebrow">Your shopping dashboard</div>', unsafe_allow_html=True)
    profile = engine.get_profile(user_id)
    if profile["cold_start"]:
        st.info("You're new here. These popular products are based on your city and age group; browse or save items to personalize your list.")
    recent = db.get_recent_products(user_id, limit=9)
    recent_products = products_by_ids(recent)
    historical_fallback = False
    if recent_products.empty:
        historical = engine.interactions[
            (engine.interactions["user_id"] == int(user_id)) & (engine.interactions["views"] > 0)]
        historical = historical.sort_values(["views", "product_id"], ascending=[False, True]).head(9)
        recent_products = products_by_ids(historical["product_id"].tolist())
        historical_fallback = not recent_products.empty
    pages = max(1, (len(recent_products) + 2) // 3)
    carousel_key = f"recent_page_{user_id}"
    current = st.session_state.get(carousel_key, 0) % pages
    with st.container(key="recent_controls"):
        heading, prev, next_page = st.columns([8, 1, 1], gap="small")
        heading.subheader("Continue where you left off")
        prev.button("Previous products", key=f"recent_prev_{user_id}", icon=":material/chevron_left:",
                    on_click=change_recent_page, args=(carousel_key, -1, pages), disabled=pages <= 1)
        next_page.button("Next products", key=f"recent_next_{user_id}", icon=":material/chevron_right:",
                         on_click=change_recent_page, args=(carousel_key, 1, pages), disabled=pages <= 1)
    if historical_fallback:
        st.caption("From your earlier shopping history. New views will appear here first.")
    if recent_products.empty:
        st.markdown('<div class="empty-state">Your next discovery starts here.<br>View a product to pick up where you left off.</div>', unsafe_allow_html=True)
    else:
        render_products(recent_products.iloc[current * 3:current * 3 + 3], "recent")
        dots = "".join(f'<span class="{"active" if index == current else ""}"></span>' for index in range(pages))
        st.markdown(f'<div class="carousel-dots" aria-label="Recent products page {current + 1} of {pages}">{dots}</div>', unsafe_allow_html=True)
    st.markdown('<div class="dashboard-section"></div>', unsafe_allow_html=True)
    st.subheader("Recommended for you")
    st.caption("A little more you, with every view and save.")
    render_products(engine.recommend("", user_id, top_n=10), "recommended", source="for_you")
    if recent:
        last = products_by_ids(recent[:1])
        if not last.empty:
            st.subheader(f"Because you viewed {last.iloc[0]['product_name']}")
            render_products(engine.similar_products(user_id, recent[0], top_n=3), "similar")
    show_saved_items()
    st.subheader("Your interests")
    left, right = st.columns(2)
    for area, column, label in ((left, "category", "Top categories"), (right, "brand", "Top brands")):
        scores = pd.Series(profile["affinities"][column], dtype=float)
        scores = scores[scores > 0].sort_values(ascending=False).head(5)
        area.caption(label)
        if scores.empty:
            area.caption("Your interests will appear as you browse.")
        else:
            area.bar_chart(scores, color="#EB873F")
    with st.expander("Manage my browsing history"):
        st.caption("Clearing deletes only this user's live events, including wishlist, cart and checkout records. Historical CSV interests remain.")
        confirmed = st.checkbox("I confirm: delete my saved activity", key=f"clear_confirm_{user_id}")
        if st.button("Clear my history", disabled=not confirmed, key=f"clear_{user_id}"):
            db.clear_user_history(user_id)
            for key in (f"selected_product_{user_id}", f"search_args_{user_id}", f"clear_confirm_{user_id}", carousel_key):
                st.session_state.pop(key, None)
            st.rerun()


# --------------------------------------------------
# ACTIVITY PAGE
# --------------------------------------------------

def show_activity():
    st.subheader("My Shopping Journey")
    events = pd.DataFrame(db.get_user_events(user_id))
    if events.empty:
        st.info("Your activity will appear here as you browse Trekka.")
        return
    state = db.get_saved_products(user_id)
    c1, c2, c3 = st.columns(3)
    c1.metric("Products Viewed", int((events["event_type"] == "view").sum()))
    c2.metric("Wishlist Items", len(state["wishlist"]))
    c3.metric("Cart Items", len(state["cart"]))
    # Searches have no product_id. A nullable integer supports both event shapes.
    events["product_id"] = pd.to_numeric(events["product_id"], errors="coerce").astype("Int64")
    events = events.merge(engine.products[["product_id", "product_name", "brand", "price"]],
                          on="product_id", how="left")
    st.dataframe(events[["timestamp", "product_name", "brand", "event_type", "price", "search_query", "source"]],
                 use_container_width=True, hide_index=True)


def chart_path(points):
    path = f"M {points[0][0]:.2f} {points[0][1]:.2f}"
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        middle = (x0 + x1) / 2
        path += f" C {middle:.2f} {y0:.2f}, {middle:.2f} {y1:.2f}, {x1:.2f} {y1:.2f}"
    return path


def activity_chart(series):
    width, baseline = 280, 170
    maximum = max(1, max(row["actions"] for row in series))
    xs = [10 + index * 260 / max(1, len(series) - 1) for index in range(len(series))]
    points = [(x, baseline - row["actions"] / maximum * 135) for x, row in zip(xs, series)]
    views = [(x, baseline - row["views"] / maximum * 135) for x, row in zip(xs, series)]
    line = chart_path(points)
    area = line + f" L {xs[-1]:.2f} {baseline} L {xs[0]:.2f} {baseline} Z"
    grid = "".join(f'<line x1="10" x2="270" y1="{y}" y2="{y}" stroke="#30323f" stroke-width="1"/>' for y in (35, 80, 125, 170))
    step = 1 if len(series) == 7 else 5
    labels = "".join(f'<text x="{x:.2f}" y="198" text-anchor="middle" fill="#9696a6" font-size="12">{row["label"]}</text>'
                     for index, (x, row) in enumerate(zip(xs, series)) if index % step == 0)
    return (f'<svg class="activity-chart" viewBox="0 0 {width} 210" role="img" aria-label="Your recorded shopping actions and product views">'
            '<defs><linearGradient id="activity-fill" x1="0" y1="0" x2="0" y2="1">'
            '<stop offset="0%" stop-color="#de7b39" stop-opacity=".55"/><stop offset="100%" stop-color="#de7b39" stop-opacity=".02"/>'
            f'</linearGradient></defs>{grid}<path d="{area}" fill="url(#activity-fill)"/>'
            f'<path d="{line}" fill="none" stroke="#e78b4d" stroke-width="2.6"/>'
            f'<path d="{chart_path(views)}" fill="none" stroke="#60718a" stroke-width="2"/>'
            f'{labels}</svg>')


def spending_chart(totals):
    total = totals["spending"] + totals["cart_value"]
    share = totals["spending"] / total if total else 0
    cart_share = totals["cart_value"] / total if total else 0
    circumference = 2 * 3.141592653589793 * 88
    inner_circumference = 2 * 3.141592653589793 * 72
    arcs = ""
    if share:
        arcs += (f'<circle cx="120" cy="120" r="88" fill="none" stroke="#df8445" stroke-width="9" '
                 f'stroke-dasharray="{share * circumference:.2f} {circumference:.2f}" stroke-linecap="round" transform="rotate(-90 120 120)"/>')
    if cart_share:
        arcs += (f'<circle cx="120" cy="120" r="72" fill="none" stroke="#60758d" stroke-width="8" '
                 f'stroke-dasharray="{cart_share * inner_circumference:.2f} {inner_circumference:.2f}" stroke-linecap="round" transform="rotate(-90 120 120)"/>')
    return (f'<svg class="spending-chart" viewBox="0 0 240 240" role="img" aria-label="Recorded spending {totals["spending"]:.2f} rupees">'
            '<circle cx="120" cy="120" r="88" fill="none" stroke="#333745" stroke-width="9"/>'
            '<circle cx="120" cy="120" r="72" fill="none" stroke="#303440" stroke-width="8"/>'
            f'{arcs}<text x="120" y="118" text-anchor="middle" fill="#f3eff4" font-family="Segoe UI,Arial,sans-serif" font-size="24">'
            f'&#8377;{totals["spending"]:,.0f}</text><text x="120" y="141" text-anchor="middle" fill="#9696a6" font-size="13">Spending</text></svg>')


def show_activity_rail():
    events = db.get_user_events(user_id)
    state = db.get_saved_products(user_id)
    totals = shopping_totals(events, engine.products, state)
    with st.container(key="activity_rail"):
        st.markdown('<div class="rail-heading">User Activity</div>', unsafe_allow_html=True)
        period = st.selectbox("Activity period", ["Weekly", "Monthly"], key=f"activity_period_{user_id}",
                              label_visibility="collapsed")
        series = activity_series(events, period)
        st.markdown(activity_chart(series), unsafe_allow_html=True)
        st.markdown('<div class="activity-legend"><span><i></i>All actions</span><span><i class="views"></i>Product views</span></div>', unsafe_allow_html=True)
        count = sum(row["actions"] for row in series)
        st.caption(f"{count} actions this {'week' if period == 'Weekly' else 'month'}")
        st.markdown('<div class="rail-subheading">User Spending</div>', unsafe_allow_html=True)
        st.markdown(spending_chart(totals), unsafe_allow_html=True)
        st.markdown(
            f'<div class="rail-footnote">{totals["purchases"]} recorded purchases &nbsp; | &nbsp; '
            f'{totals["cart_count"]} items in cart<br>Cart value &#8377;{totals["cart_value"]:,.0f}'
            '<br>Spending reflects simulated checkouts.</div>', unsafe_allow_html=True)



# Page routing keeps all actions tied to the selected profile.
with st.container(key="workspace"):
    content, activity_panel = st.columns([3.05, 1.12], gap="large")
    with content:
        if page == "Discover":
            st.markdown('<div class="dashboard-eyebrow">Find your next favourite</div>', unsafe_allow_html=True)
            show_discover()
            show_product_details()
        elif page == "For You":
            show_recommendations()
            show_product_details()
        elif page == "My Activity":
            st.markdown('<div class="dashboard-eyebrow">Your shopping journey</div>', unsafe_allow_html=True)
            show_activity()
        elif page == "Cart":
            st.markdown('<div class="dashboard-eyebrow">Saved for a little later</div>', unsafe_allow_html=True)
            show_saved_items()
            show_product_details()
    with activity_panel:
        show_activity_rail()

st.markdown('<div class="dashboard-footer">TREKKA &nbsp; | &nbsp; Tracking your shopping journey</div>', unsafe_allow_html=True)
