import json
import re
from typing import Optional
import pandas as pd
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

class ColumnMapping(BaseModel):
    bill_date: Optional[str] = Field(None, description="Exact column name for transaction/invoice date")
    bill_id: Optional[str] = Field(None, description="Exact column name for bill/invoice/voucher number, or null")
    raw_sku_name: Optional[str] = Field(None, description="Exact column name for product/item/medicine name")
    quantity: Optional[str] = Field(None, description="Exact column name for billed quantity sold")
    free_qty: Optional[str] = Field(None, description="Exact column name for free/scheme quantity, or null")
    net_amount: Optional[str] = Field(None, description="Exact column name for total line sales amount")
    batch_no: Optional[str] = Field(None, description="Exact column name for Batch/Lot number if present, else null")
    expiry_date: Optional[str] = Field(None, description="Exact column name for Expiry date if present, else null")
    unit_cost_price: Optional[str] = Field(None, description="Exact column name for Purchase/Cost rate if present, else null")

def _strip_symbols_to_float(series: pd.Series) -> pd.Series:
    """Removes all symbols, currency signs, commas, and unit text; keeps only valid numeric sign and decimal."""
    cleaned = series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    extracted = cleaned.str.extract(r"(-?\d+\.?\d*|-?\.\d+)")[0]
    return pd.to_numeric(extracted, errors="coerce").fillna(0.0)

def load_raw_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file, header=None, dtype=str)
    if name.endswith(".xls"):
        return pd.read_excel(uploaded_file, header=None, dtype=str, engine="xlrd")
    return pd.read_excel(uploaded_file, header=None, dtype=str, engine="openpyxl")

def detect_header_row(raw_df: pd.DataFrame) -> int:
    keys = {"date", "item", "product", "particulars", "stock", "qty", "quantity", "amount", "value", "bill", "invoice", "voucher", "rate", "batch", "exp"}
    best_row, max_hits = 0, 0
    for idx in range(min(15, len(raw_df))):
        vals = [str(v).strip().lower() for v in raw_df.iloc[idx].dropna()]
        hits = sum(1 for v in vals if any(k in v for k in keys))
        if hits > max_hits:
            max_hits, best_row = hits, idx
    return best_row

def fallback_rule_mapper(columns: list[str]) -> dict:
    m = {k: None for k in ColumnMapping.model_fields.keys()}
    for col in columns:
        c = col.lower().strip()
        if not m["bill_date"] and any(k in c for k in ["date", "dt"]) and "exp" not in c:
            m["bill_date"] = col
        elif not m["bill_id"] and any(k in c for k in ["bill", "inv", "voucher", "vch", "receipt"]):
            m["bill_id"] = col
        elif not m["raw_sku_name"] and any(k in c for k in ["item", "product", "stock", "particular", "medicine", "desc", "name"]) and "party" not in c and "customer" not in c:
            m["raw_sku_name"] = col
        elif not m["free_qty"] and "free" in c:
            m["free_qty"] = col
        elif not m["quantity"] and any(k in c for k in ["qty", "quantity", "units", "pcs"]):
            m["quantity"] = col
        elif not m["net_amount"] and any(k in c for k in ["amount", "amt", "value", "total", "net"]):
            m["net_amount"] = col
        elif not m["batch_no"] and "batch" in c:
            m["batch_no"] = col
        elif not m["expiry_date"] and "exp" in c:
            m["expiry_date"] = col
        elif not m["unit_cost_price"] and any(k in c for k in ["cost", "pur", "landing"]):
            m["unit_cost_price"] = col
    return m

def ai_column_mapper(df_preview: pd.DataFrame, key: str) -> dict:
    client = genai.Client(api_key=key)
    sample_csv = df_preview.head(4).to_csv(index=False)
    prompt = f"Map Indian POS columns (Marg/Vyapar/Tally/BUSY) to our canonical schema. Return exact column names or null.\n{sample_csv}"
    resp = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=ColumnMapping, temperature=0.0)
    )
    return json.loads(resp.text)

def clean_and_standardize(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    clean = pd.DataFrame()
    sku_col = mapping.get("raw_sku_name")
    if not sku_col or sku_col not in df.columns:
        raise ValueError("Product / Item Name column must be mapped.")
    clean["raw_sku_name"] = df[sku_col].astype(str).str.strip()
    bad = clean["raw_sku_name"].isin(["", "nan", "None", "NaN"]) | clean["raw_sku_name"].str.lower().str.contains(r"^(grand\s*)?total\b|^sub\s*total\b", regex=True)
    df_v, clean = df[~bad].copy(), clean[~bad].copy()

    date_col = mapping.get("bill_date")
    if not date_col or date_col not in df_v.columns:
        raise ValueError("Date column must be mapped.")
    clean["bill_date"] = pd.to_datetime(df_v[date_col].replace(["", "nan", "None"], pd.NA).ffill(), dayfirst=True, errors="coerce")

    bill_col = mapping.get("bill_id")
    clean["bill_id"] = df_v[bill_col].replace(["", "nan", "None"], pd.NA).ffill().fillna("UNKNOWN") if (bill_col and bill_col in df_v.columns) else "UNKNOWN"

    qty_col = mapping.get("quantity")
    if not qty_col or qty_col not in df_v.columns:
        raise ValueError("Quantity column must be mapped.")
    clean["quantity"] = _strip_symbols_to_float(df_v[qty_col])
    free_col = mapping.get("free_qty")
    if free_col and free_col in df_v.columns:
        clean["quantity"] += _strip_symbols_to_float(df_v[free_col])

    amt_col = mapping.get("net_amount")
    if not amt_col or amt_col not in df_v.columns:
        raise ValueError("Amount column must be mapped.")
    clean["net_amount"] = _strip_symbols_to_float(df_v[amt_col])

    batch_col = mapping.get("batch_no")
    clean["batch_no"] = df_v[batch_col].astype(str).str.strip() if (batch_col and batch_col in df_v.columns) else None

    exp_col = mapping.get("expiry_date")
    clean["expiry_date"] = pd.to_datetime(df_v[exp_col], dayfirst=True, errors="coerce") if (exp_col and exp_col in df_v.columns) else pd.NaT

    cost_col = mapping.get("unit_cost_price")
    clean["unit_cost_price"] = _strip_symbols_to_float(df_v[cost_col]) if (cost_col and cost_col in df_v.columns) else pd.NA

    return clean.dropna(subset=["bill_date"]).reset_index(drop=True)
