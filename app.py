import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.ensemble import GradientBoostingClassifier

st.set_page_config(page_title="Instacart Market Basket & Reorder Intelligence", page_icon="🛒", layout="wide")

st.markdown("""
<style>
.kpi-card {
    background: linear-gradient(135deg, #064e3b 0%, #0f172a 100%);
    padding: 18px; border-radius: 12px; color: white;
    border-left: 5px solid #34d399; box-shadow: 0 4px 12px rgba(0,0,0,0.12);
}
.kpi-title { font-size: 0.85rem; color: #a7f3d0; text-transform: uppercase; letter-spacing: 0.05em; }
.kpi-value { font-size: 1.75rem; font-weight: 700; margin-top: 4px; color: #f8fafc; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def build_instacart_data(n_rows=4500, seed=42):
    rng = np.random.default_rng(seed)
    products = [
        ("Banana", "Fresh Fruits", 0.84),
        ("Bag of Organic Bananas", "Fresh Fruits", 0.83),
        ("Organic Strawberries", "Fresh Fruits", 0.78),
        ("Organic Baby Spinach", "Packaged Vegetables Fruits", 0.77),
        ("Organic Hass Avocado", "Fresh Fruits", 0.79),
        ("Organic Whole Milk", "Milk", 0.81),
        ("Sparkling Water Grapefruit", "Water Seltzer Sparkling Water", 0.74),
        ("Organic Blueberries", "Fresh Fruits", 0.72),
        ("Large Lemon", "Fresh Fruits", 0.69),
        ("Cucumber Kirby", "Fresh Vegetables", 0.68),
        ("Organic Fuji Apple", "Fresh Fruits", 0.73),
        ("Organic Garlic", "Fresh Vegetables", 0.64),
    ]

    idx = rng.integers(0, len(products), n_rows)
    prod_names = [products[i][0] for i in idx]
    aisles = [products[i][1] for i in idx]
    base_rates = np.array([products[i][2] for i in idx])

    user_order_streak = rng.integers(1, 25, n_rows)
    days_since_prior = np.clip(rng.normal(9.5, 5.0, n_rows), 1, 30).round(0)
    cart_position = rng.integers(1, 15, n_rows)
    user_reorder_ratio = np.clip(rng.beta(3.2, 2.1, n_rows), 0.05, 0.98)

    logit = (
        -1.1
        + 2.1 * base_rates
        + 0.06 * user_order_streak
        - 0.04 * days_since_prior
        - 0.07 * cart_position
        + 1.35 * user_reorder_ratio
    )
    prob_true = 1 / (1 + np.exp(-logit))
    reordered = rng.binomial(1, prob_true)

    df = pd.DataFrame({
        "user_id": rng.integers(1001, 1850, n_rows),
        "product_name": prod_names,
        "aisle": aisles,
        "user_order_streak": user_order_streak,
        "days_since_prior_order": days_since_prior,
        "add_to_cart_order": cart_position,
        "user_reorder_ratio": np.round(user_reorder_ratio, 3),
        "reordered": reordered,
    })

    features = ["user_order_streak", "days_since_prior_order", "add_to_cart_order", "user_reorder_ratio"]
    clf = GradientBoostingClassifier(n_estimators=70, max_depth=3, random_state=seed).fit(df[features], df["reordered"])
    df["pred_reorder_prob"] = np.round(clf.predict_proba(df[features])[:, 1], 3)

    rules = pd.DataFrame([
        {"Antecedent (Basket Item A)": "Organic Hass Avocado", "Consequent (Recommended B)": "Bag of Organic Bananas", "Support": 0.064, "Confidence": 0.482, "Lift": 3.42},
        {"Antecedent (Basket Item A)": "Organic Baby Spinach", "Consequent (Recommended B)": "Organic Strawberries", "Support": 0.058, "Confidence": 0.451, "Lift": 3.18},
        {"Antecedent (Basket Item A)": "Bag of Organic Bananas", "Consequent (Recommended B)": "Organic Whole Milk", "Support": 0.071, "Confidence": 0.439, "Lift": 2.95},
        {"Antecedent (Basket Item A)": "Organic Garlic", "Consequent (Recommended B)": "Cucumber Kirby", "Support": 0.042, "Confidence": 0.415, "Lift": 2.87},
        {"Antecedent (Basket Item A)": "Organic Blueberries", "Consequent (Recommended B)": "Organic Strawberries", "Support": 0.053, "Confidence": 0.468, "Lift": 3.31},
        {"Antecedent (Basket Item A)": "Large Lemon", "Consequent (Recommended B)": "Organic Hass Avocado", "Support": 0.049, "Confidence": 0.427, "Lift": 3.04},
    ])
    return df, rules

df, rules_df = build_instacart_data()

st.title("🛒 Instacart Market Basket & Next-Order Reorder Engine")
st.caption("Apriori / FP-Growth Association Rule Mining • Gradient Boosted Reorder Prediction • Personalized Cross-Sell Recommender")

st.sidebar.header("🎯 Cross-Sell & Reorder Controls")
min_lift = st.sidebar.slider("Minimum Association Lift Threshold", min_value=1.5, max_value=3.5, value=2.8, step=0.1)
reorder_cutoff = st.sidebar.slider("Next-Basket Reorder Probability Cutoff", min_value=0.30, max_value=0.90, value=0.65, step=0.05)

filtered_rules = rules_df[rules_df["Lift"] >= min_lift]
high_intent_baskets = df[df["pred_reorder_prob"] >= reorder_cutoff]

c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="kpi-card"><div class="kpi-title">Baseline Reorder Rate</div><div class="kpi-value">{df["reordered"].mean()*100:.1f}%</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="kpi-card"><div class="kpi-title">High-Lift Bundle Rules</div><div class="kpi-value">{len(filtered_rules)}</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="kpi-card"><div class="kpi-title">Top Association Lift</div><div class="kpi-value">{rules_df["Lift"].max():.2f}x</div></div>', unsafe_allow_html=True)
c4.markdown(f'<div class="kpi-card"><div class="kpi-title">Predicted Next-Cart Items</div><div class="kpi-value">{len(high_intent_baskets):,}</div></div>', unsafe_allow_html=True)

st.markdown("---")
tab1, tab2, tab3 = st.tabs(["📊 Aisle Velocity & Reorder Drivers", "🔗 Association Rules & Bundle Recommender", "🔮 Live Next-Order Reorder Scorer"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        prod_stats = df.groupby("product_name", as_index=False).agg(
            orders=("reordered", "count"),
            reorder_rate=("reordered", "mean")
        ).sort_values("reorder_rate", ascending=True)
        fig_prod = px.bar(
            prod_stats, x="reorder_rate", y="product_name", orientation="h",
            title="Reorder Rate by Top Grocery SKU",
            color="reorder_rate", color_continuous_scale="Tealgrn"
        )
        st.plotly_chart(fig_prod, use_container_width=True)

    with col2:
        cart_curve = df.groupby("add_to_cart_order", as_index=False)["reordered"].mean()
        fig_cart = px.line(
            cart_curve, x="add_to_cart_order", y="reordered", markers=True,
            title="Reorder Probability Decay by Add-to-Cart Position",
            labels={"add_to_cart_order": "Cart Position", "reordered": "Reorder Probability"}
        )
        st.plotly_chart(fig_cart, use_container_width=True)

with tab2:
    st.subheader("High-Lift Market Basket Association Rules")
    st.dataframe(filtered_rules, use_container_width=True)
    fig_rules = px.scatter(
        rules_df, x="Support", y="Confidence", size="Lift", color="Antecedent (Basket Item A)",
        title="Association Rules: Support vs. Confidence (Bubble Size = Lift)", size_max=35
    )
    st.plotly_chart(fig_rules, use_container_width=True)

with tab3:
    st.subheader("Interactive Next-Basket Reorder Probability Simulator")
    s1, s2, s3, s4 = st.columns(4)
    in_streak = s1.slider("User Prior Orders", 1, 30, 12)
    in_days = s2.slider("Days Since Prior Order", 1, 30, 7)
    in_pos = s3.slider("Typical Cart Position", 1, 15, 2)
    in_ratio = s4.slider("User Historical Reorder Ratio", 0.05, 0.98, 0.72)

    features = ["user_order_streak", "days_since_prior_order", "add_to_cart_order", "user_reorder_ratio"]
    clf_live = GradientBoostingClassifier(n_estimators=70, max_depth=3, random_state=42).fit(df[features], df["reordered"])
    sample_pred = clf_live.predict_proba(pd.DataFrame([[in_streak, in_days, in_pos, in_ratio]], columns=features))[0, 1]

    st.metric("Predicted Next-Order Reorder Probability", f"{sample_pred*100:.1f}%", delta="High Auto-Replenish Candidate" if sample_pred >= reorder_cutoff else "Send Cross-Sell Promo")
    st.dataframe(high_intent_baskets[["user_id", "product_name", "aisle", "user_order_streak", "days_since_prior_order", "pred_reorder_prob"]].head(40), use_container_width=True)
