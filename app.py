import pandas as pd
import streamlit as st
from parser import load_raw_file, detect_header_row, fallback_rule_mapper, ai_column_mapper, clean_and_standardize
from analytics import ai_normalize_skus, build_predictability_matrix, compute_market_basket, generate_ai_advisor_summary

st.set_page_config(page_title="Retail & Pharmacy AI Inventory Pilot", page_icon="📊", layout="wide")

if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0

def reset_app_state():
    for key in ["sig", "map", "staged_df", "clean_df", "matrix", "basket_df", "advice"]:
        st.session_state.pop(key, None)
    st.session_state["uploader_key"] += 1
    st.rerun()

title_col, reset_col = st.columns([5, 1])
with title_col:
    st.title("📊 Retail & Pharmacy AI Predictability & Inventory Pilot")
with reset_col:
    st.write("")
    if st.button("🔄 Reset App", type="secondary", use_container_width=True):
        reset_app_state()

with st.sidebar:
    st.header("⚙️ Store & AI Settings")
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""

    if secret_key:
        api_key = secret_key
        st.success("🟢 AI Engine Connected (Secured)")
    else:
        api_key = st.text_input("Gemini API Key", type="password", placeholder="AIzaSy...")
    store_type = st.selectbox("Store Category", ["Pharmacy / Medical Store", "Grocery / Kirana Store"])
    advisor_lang = st.radio("Advisor Language", ["Hindi", "Hinglish", "English"], horizontal=True)
    lead_time = st.slider("Distributor Delivery Lead Time (Days)", min_value=1, max_value=10, value=3)

    st.divider()
    if st.button("🔄 Reset / Start Over", key="sidebar_reset", use_container_width=True):
        reset_app_state()

uploaded = st.file_uploader(
    "Upload POS Sales Report (.xlsx, .xls, .csv)",
    type=["xlsx", "xls", "csv"],
    key=f"uploader_{st.session_state['uploader_key']}"
)

if uploaded:
    try:
        raw_df = load_raw_file(uploaded)
        h_idx = detect_header_row(raw_df)
        cols = [str(c).strip() or f"Col_{i}" for i, c in enumerate(raw_df.iloc[h_idx].fillna(""))]
        df_data = raw_df.iloc[h_idx + 1:].copy().reset_index(drop=True)
        df_data.columns = cols

        sig = f"{uploaded.name}_{uploaded.size}_{bool(api_key)}"
        if st.session_state.get("sig") != sig:
            for key in ["staged_df", "clean_df", "matrix", "basket_df", "advice"]:
                st.session_state.pop(key, None)
            try:
                st.session_state["map"] = ai_column_mapper(df_data, api_key) if api_key else fallback_rule_mapper(cols)
            except Exception:
                st.session_state["map"] = fallback_rule_mapper(cols)
            st.session_state["sig"] = sig

        with st.expander("1️⃣ Step 1: Verify Column Mapping & Clean Data", expanded=("matrix" not in st.session_state)):
            m = st.session_state["map"]
            opts = ["(None)"] + cols
            idx = lambda k: opts.index(m.get(k)) if m.get(k) in opts else 0

            c1, c2, c3 = st.columns(3)
            s_date = c1.selectbox("Bill Date *", opts, index=idx("bill_date"))
            s_bill = c1.selectbox("Bill No. (Optional)", opts, index=idx("bill_id"))
            s_sku = c2.selectbox("Product Name *", opts, index=idx("raw_sku_name"))
            s_qty = c2.selectbox("Quantity *", opts, index=idx("quantity"))
            s_amt = c3.selectbox("Net Amount *", opts, index=idx("net_amount"))
            s_free = c3.selectbox("Free Qty (Optional)", opts, index=idx("free_qty"))

            if st.button("✅ Clean & Preview Standardized Data", type="secondary"):
                final_map = {k: (None if v == "(None)" else v) for k, v in [
                    ("bill_date", s_date), ("bill_id", s_bill), ("raw_sku_name", s_sku),
                    ("quantity", s_qty), ("net_amount", s_amt), ("free_qty", s_free)
                ]}
                st.session_state["staged_df"] = clean_and_standardize(df_data, final_map)
                for key in ["clean_df", "matrix", "basket_df", "advice"]:
                    st.session_state.pop(key, None)

        if "staged_df" in st.session_state:
            sdf = st.session_state["staged_df"]
            st.subheader("🧹 Cleaned & Standardized Data Preview")

            months = max(1, round((sdf["bill_date"].max() - sdf["bill_date"].min()).days / 30.44, 1))
            tier = "Tier 1: Starter (<6m)" if months < 6 else ("Tier 2: Growth (6-24m)" if months <= 24 else "Tier 3: Pro (>24m)")

            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Clean Line Items", f"{len(sdf):,}")
            p2.metric("Raw Unique SKUs", f"{sdf['raw_sku_name'].nunique():,}")
            p3.metric("Detected Tier", f"{tier} ({months}m)")
            p4.metric("Cleaned Revenue", f"₹{sdf['net_amount'].sum():,.0f}")

            st.dataframe(sdf.head(15), use_container_width=True)

            col_dl, col_run = st.columns([1, 2])
            with col_dl:
                st.download_button(
                    "⬇️ Download Clean CSV",
                    sdf.to_csv(index=False).encode("utf-8"),
                    "cleaned_pos_data.csv",
                    "text/csv"
                )
            with col_run:
                run_analytics = st.button("🚀 Proceed to Step 2: Run AI Analytics & Predictability Engine", type="primary")

            if run_analytics:
                cdf = sdf.copy()
                with st.spinner("🤖 AI is merging duplicate SKUs, detecting stockouts & building your matrix..."):
                    unique_skus = cdf["raw_sku_name"].unique().tolist()
                    sku_map_df = ai_normalize_skus(unique_skus, store_type, api_key)
                    cdf = cdf.merge(sku_map_df, on="raw_sku_name", how="left")
                    cdf["canonical_sku"] = cdf["canonical_sku"].fillna(cdf["raw_sku_name"])
                    cdf["category"] = cdf["category"].fillna("General")

                    matrix = build_predictability_matrix(cdf, lead_time_days=lead_time)
                    basket_df = compute_market_basket(cdf)
                    advice = generate_ai_advisor_summary(matrix, basket_df, store_type, advisor_lang, api_key)

                st.session_state["clean_df"] = cdf
                st.session_state["matrix"] = matrix
                st.session_state["basket_df"] = basket_df
                st.session_state["advice"] = advice
                st.rerun()

        if "matrix" in st.session_state:
            cdf = st.session_state["clean_df"]
            matrix = st.session_state["matrix"]
            basket_df = st.session_state["basket_df"]
            months = max(1, round((cdf["bill_date"].max() - cdf["bill_date"].min()).days / 30.44, 1))

            st.divider()
            st.subheader("📈 Step 2: AI Store Health & Predictability Dashboard")

            total_rev = cdf["net_amount"].sum()
            total_lost = matrix["Est. Lost Sales (Rs)"].sum()
            dead_count = (matrix["Days Since Last Sale"] > 60).sum()
            merged_skus = cdf["raw_sku_name"].nunique() - cdf["canonical_sku"].nunique()

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Sales Revenue", f"₹{total_rev:,.0f}")
            k2.metric("Est. Lost Sales (Stockouts)", f"₹{total_lost:,.0f}", delta=f"-₹{total_lost:,.0f} leakage", delta_color="inverse")
            k3.metric("Dead Stock SKUs (>60d)", f"{dead_count} Items")
            k4.metric("Clean Active SKUs", f"{cdf['canonical_sku'].nunique()}", delta=f"{merged_skus} duplicates merged" if merged_skus > 0 else None)

            st.info(f"### 🧠 AI Retail Advisor ({advisor_lang})\n{st.session_state['advice']}")

            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "📦 Stock Predictability & Reorder",
                "🏆 Top 10 & Least 10 Items",
                "📅 Monthly & Category Trends",
                "🛒 Frequently Bought Together",
                "🔮 Inventory OS Preview"
            ])

            with tab1:
                status_filter = st.multiselect(
                    "Filter by Inventory Status",
                    options=matrix["Inventory Status"].unique().tolist(),
                    default=matrix["Inventory Status"].unique().tolist()
                )
                st.dataframe(matrix[matrix["Inventory Status"].isin(status_filter)], use_container_width=True)

                reorder_list = matrix[matrix["Inventory Status"].str.contains("Stocked Out|Frequent")][
                    ["Product (Normalized)", "Category", "True Daily Velocity", "Reorder Point (Units)", "30-Day Order Qty"]
                ]
                if not reorder_list.empty:
                    st.download_button(
                        "⬇️ Download Distributor Reorder Sheet (CSV)",
                        reorder_list.to_csv(index=False).encode("utf-8"),
                        "distributor_reorder_list.csv",
                        "text/csv"
                    )

            with tab2:
                rank_by = st.radio("Rank Products By:", ["Total Qty (Units Sold)", "Revenue (Rs)"], horizontal=True)
                sort_col = "Total Qty" if "Qty" in rank_by else "Revenue (Rs)"
                cols_show = ["Product (Normalized)", "Category", "Total Qty", "Revenue (Rs)", "Inventory Status"]

                top10 = matrix.sort_values(sort_col, ascending=False).head(10)[cols_show].reset_index(drop=True)
                least10 = matrix.sort_values(sort_col, ascending=True).head(10)[cols_show].reset_index(drop=True)

                c_top, c_least = st.columns(2)
                with c_top:
                    st.markdown("### 🥇 Top 10 Best-Selling Items")
                    st.dataframe(top10, use_container_width=True)
                    st.bar_chart(top10.set_index("Product (Normalized)")[sort_col])
                with c_least:
                    st.markdown("### 🐢 Least 10 Slow-Moving Items")
                    st.dataframe(least10, use_container_width=True)
                    st.bar_chart(least10.set_index("Product (Normalized)")[sort_col])

            with tab3:
                cdf["Month"] = cdf["bill_date"].dt.to_period("M").astype(str)
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Monthly Revenue Trend (₹)**")
                    st.bar_chart(cdf.groupby("Month")["net_amount"].sum())
                with col_b:
                    st.markdown("**Revenue by AI-Detected Category (₹)**")
                    st.bar_chart(cdf.groupby("category")["net_amount"].sum().sort_values(ascending=False))

                st.markdown("**Month-by-Month Item Sales Breakdown**")
                pivot_monthly = cdf.pivot_table(index="canonical_sku", columns="Month", values="quantity", aggfunc="sum", fill_value=0)
                st.dataframe(pivot_monthly, use_container_width=True)

            with tab4:
                if months < 6:
                    st.info("ℹ️ **Tier 1 (< 6 Months Data):** Market Basket analysis unlocks in Tier 2 (6+ months).")
                elif basket_df.empty:
                    st.warning("⚠️ Not enough multi-item invoices (Bill No.) found to generate product pairs.")
                else:
                    st.dataframe(basket_df, use_container_width=True)

            with tab5:
                st.markdown("### 🔮 Upcoming Full Inventory Management Module")
                st.markdown("""
                - **Live Stock Ledger:** Opening Stock + AI-Scanned Distributor Purchase Bills (PDF/Photo) − Daily POS Sales
                - **Pharmacy Expiry Shield:** Automatic alerts 90 days before batch expiry to claim distributor credit notes.
                - **1-Click WhatsApp Distributor Ordering:** Group your 30-Day Order Qty column by supplier and send on WhatsApp.
                """)
                has_batch = cdf["batch_no"].notna().any()
                has_exp = cdf["expiry_date"].notna().any()
                st.success(f"Schema Readiness Check: Batch Column Detected = **{has_batch}** | Expiry Column Detected = **{has_exp}**")

    except Exception as e:
        st.error(f"Error: {e}")

