import json
import re
import numpy as np
import pandas as pd
from google import genai
from google.genai import types
from mlxtend.frequent_patterns import apriori, association_rules
from pydantic import BaseModel, Field


class SkuItem(BaseModel):
    raw_name: str = Field(..., description="Exact input SKU string")
    canonical_name: str = Field(..., description="Clean product name merging spelling duplicates")
    category: str = Field(..., description="Retail or medical category")
    velocity_type: str = Field(..., description="Chronic / Daily Essential or Acute / Seasonal")


class SkuCatalog(BaseModel):
    items: list[SkuItem]


def offline_sku_cleaner(unique_skus: list[str]) -> pd.DataFrame:
    records = []
    for raw in unique_skus:
        norm = re.sub(r"[^a-zA-Z0-9\s]", " ", str(raw)).strip()
        norm = re.sub(r"\s+", " ", norm).title()
        records.append({
            "raw_sku_name": raw,
            "canonical_sku": norm,
            "category": "Uncategorized (Offline)",
            "velocity_type": "Standard",
        })
    return pd.DataFrame(records)


def ai_normalize_skus(unique_skus: list[str], store_type: str, api_key: str) -> pd.DataFrame:
    if not api_key or not unique_skus:
        return offline_sku_cleaner(unique_skus)

    client = genai.Client(api_key=api_key)
    all_records = []

    for i in range(0, len(unique_skus), 150):
        batch = unique_skus[i : i + 150]
        prompt = (
            f"Standardize these Indian {store_type} POS item names. "
            "Merge obvious spelling/format duplicates into the exact same canonical_name "
            "(e.g., 'DOLO 650MG TAB' and 'Dolo-650 Tab' -> 'Dolo 650mg Tablet'). "
            f"Assign category and velocity_type.\nRaw SKUs: {json.dumps(batch)}"
        )
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=SkuCatalog,
                temperature=0.0,
            ),
        )
        parsed = json.loads(resp.text)
        for item in parsed.get("items", []):
            all_records.append({
                "raw_sku_name": item["raw_name"],
                "canonical_sku": item["canonical_name"],
                "category": item["category"],
                "velocity_type": item["velocity_type"],
            })

    mapped_df = pd.DataFrame(all_records)
    if mapped_df.empty:
        return offline_sku_cleaner(unique_skus)

    missing = set(unique_skus) - set(mapped_df["raw_sku_name"])
    if missing:
        mapped_df = pd.concat([mapped_df, offline_sku_cleaner(list(missing))], ignore_index=True)
    return mapped_df.drop_duplicates(subset=["raw_sku_name"])
def build_predictability_matrix(df: pd.DataFrame, lead_time_days: int = 3) -> pd.DataFrame:
    max_date = df["bill_date"].max()
    sku_rows = []

    for sku, grp in df.groupby("canonical_sku"):
        total_qty = grp["quantity"].sum()
        total_rev = grp["net_amount"].sum()
        avg_price = (total_rev / total_qty) if total_qty > 0 else 0.0
        category = grp["category"].iloc[0]

        daily = grp.groupby(grp["bill_date"].dt.floor("D"))["quantity"].sum().sort_index()
        active_days = len(daily)
        first_sale = daily.index.min()
        last_sale = daily.index.max()
        days_since_last_sale = (max_date.floor("D") - last_sale).days

        item_window_days = max(1, (max_date.floor("D") - first_sale).days + 1)
        avg_gap_days = item_window_days / active_days

        stockout_days = 0
        if active_days >= 3 and avg_gap_days <= 7:
            gaps = daily.index.to_series().diff().dt.days.dropna()
            threshold = max(4.0, 3.0 * avg_gap_days)
            abnormal_gaps = gaps[gaps > threshold]
            stockout_days = int((abnormal_gaps - avg_gap_days).sum())

        currently_stocked_out = (days_since_last_sale > max(4.0, 3.0 * avg_gap_days)) and (days_since_last_sale <= 45)
        if currently_stocked_out:
            stockout_days += int(days_since_last_sale - avg_gap_days)

        in_stock_days = max(1, item_window_days - stockout_days)
        true_daily_velocity = total_qty / in_stock_days
        lost_revenue = round(stockout_days * true_daily_velocity * avg_price, 0)

        reorder_point = int(np.ceil(true_daily_velocity * lead_time_days * 1.5))
        monthly_order = int(np.ceil(true_daily_velocity * 30))

        if days_since_last_sale > 60:
            status = "Dead Stock (>60d idle)"
        elif currently_stocked_out:
            status = "Likely Stocked Out Now"
        elif stockout_days >= 5:
            status = "Frequent Stockouts"
        else:
            status = "Healthy"

        sku_rows.append({
            "Product (Normalized)": sku,
            "Category": category,
            "Total Qty": round(total_qty, 1),
            "Revenue (Rs)": round(total_rev, 0),
            "Avg Unit Price (Rs)": round(avg_price, 2),
            "True Daily Velocity": round(true_daily_velocity, 2),
            "Stockout Days": stockout_days,
            "Est. Lost Sales (Rs)": lost_revenue,
            "Days Since Last Sale": int(days_since_last_sale),
            "Reorder Point (Units)": reorder_point,
            "30-Day Order Qty": monthly_order,
            "Inventory Status": status,
        })

    matrix = pd.DataFrame(sku_rows).sort_values("Revenue (Rs)", ascending=False).reset_index(drop=True)
    total_store_rev = matrix["Revenue (Rs)"].sum()

    if total_store_rev > 0:
        cum_pct = (matrix["Revenue (Rs)"].cumsum() / total_store_rev) * 100
        matrix["ABC Class"] = np.where(
            cum_pct <= 80, "A (Top Driver)",
            np.where(cum_pct <= 95, "B (Steady)", "C (Slow/Long Tail)")
        )
    else:
        matrix["ABC Class"] = "C (Slow/Long Tail)"

    return matrix


def compute_market_basket(df: pd.DataFrame, min_support: float = 0.01) -> pd.DataFrame:
    valid_bills = df[df["bill_id"].notna() & (df["bill_id"] != "UNKNOWN")].copy()
    if valid_bills["bill_id"].nunique() < 15:
        return pd.DataFrame()

    top_skus = valid_bills["canonical_sku"].value_counts().head(80).index
    filtered = valid_bills[valid_bills["canonical_sku"].isin(top_skus)]
    basket = filtered.groupby(["bill_id", "canonical_sku"])["quantity"].sum().unstack().fillna(0)
    basket_bool = basket > 0
    basket_bool = basket_bool[basket_bool.sum(axis=1) >= 2]

    if len(basket_bool) < 10:
        return pd.DataFrame()

    freq_items = apriori(basket_bool, min_support=min_support, use_colnames=True)
    if freq_items.empty:
        return pd.DataFrame()

    rules = association_rules(freq_items, metric="lift", min_threshold=1.1)
    if rules.empty:
        return pd.DataFrame()

    rules["Item A"] = rules["antecedents"].apply(lambda x: ", ".join(list(x)))
    rules["Bought With (Item B)"] = rules["consequents"].apply(lambda x: ", ".join(list(x)))
    rules["Co-Occurrence %"] = (rules["confidence"] * 100).round(1)
    rules["Lift Score"] = rules["lift"].round(2)

    return (
        rules[["Item A", "Bought With (Item B)", "Co-Occurrence %", "Lift Score"]]
        .sort_values(["Lift Score", "Co-Occurrence %"], ascending=False)
        .drop_duplicates(subset=["Lift Score"])
        .head(10)
        .reset_index(drop=True)
    )


def generate_ai_advisor_summary(matrix: pd.DataFrame, basket_df: pd.DataFrame, store_type: str, language: str, api_key: str) -> str:
    if not api_key:
        top_lost = matrix.sort_values("Est. Lost Sales (Rs)", ascending=False).head(2)
        dead = matrix[matrix["Days Since Last Sale"] > 60].head(2)
        lines = ["**Offline Rule-Based Action Plan (Add Gemini Key for deeper AI advice):**"]
        for _, r in top_lost.iterrows():
            if r["Est. Lost Sales (Rs)"] > 0:
                lines.append(f"- **Reorder Urgently:** {r['Product (Normalized)']} had {r['Stockout Days']} stockout days (~Rs {r['Est. Lost Sales (Rs)']:,.0f} lost sales). Maintain a buffer of **{r['Reorder Point (Units)']} units**.")
        for _, r in dead.iterrows():
            lines.append(f"- **Clear Dead Stock:** {r['Product (Normalized)']} hasn't sold in {r['Days Since Last Sale']} days. Discount or bundle it to free up cash.")
        return "\n".join(lines)

    client = genai.Client(api_key=api_key)
    top_stockouts = matrix.sort_values("Est. Lost Sales (Rs)", ascending=False).head(5)[
        ["Product (Normalized)", "Category", "True Daily Velocity", "Stockout Days", "Est. Lost Sales (Rs)", "30-Day Order Qty"]
    ].to_dict(orient="records")
    dead_stock = matrix[matrix["Days Since Last Sale"] > 60].head(5)[
        ["Product (Normalized)", "Category", "Days Since Last Sale", "Revenue (Rs)"]
    ].to_dict(orient="records")
    baskets = basket_df.head(3).to_dict(orient="records") if not basket_df.empty else []

    lang_note = "Write in natural, clear Hindi (Devanagari script) as spoken by Indian shopkeepers, keeping product/medicine names and numbers easy to read." if language == "Hindi" else ("Write in natural Hindi-English mix (Hinglish) as spoken by Indian shopkeepers." if language == "Hinglish" else "Write in clear, crisp English.")
    prompt = (
        f"You are a practical retail inventory advisor for an Indian {store_type}. {lang_note} "
        "Give 4 bulleted actions covering: 1) Immediate Reorders, 2) Dead-Stock Cash Recovery, "
        "3) Cross-Sell Bundling, and 4) One Category/Seasonal Tip.\n"
        f"Stockout Risks: {json.dumps(top_stockouts)}\n"
        f"Dead Stock: {json.dumps(dead_stock)}\n"
        f"Bought Together: {json.dumps(baskets)}"
    )
    resp = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3),
    )
    return resp.text
