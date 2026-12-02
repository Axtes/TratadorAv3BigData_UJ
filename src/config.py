from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"

for _d in (RAW, INTERIM, PROCESSED, TABLES, FIGS):
    _d.mkdir(parents=True, exist_ok=True)

# --- Fonte dos dados -------------------------------------------------------
# Base original: Brazilian E-Commerce Public Dataset by Olist (Kaggle, CC BY-NC-SA 4.0)
KAGGLE_URL = "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"
# Cópia dos mesmos CSVs usada para o download automatizado (commit fixado)
MIRROR_REPO = "ruan-narici/brazilian-ecommerce-analytics"
MIRROR_COMMIT = "55114cda24bbbd1f15a218e729a9d310b52ddbb2"
MIRROR_BASE = (
    f"https://raw.githubusercontent.com/{MIRROR_REPO}/{MIRROR_COMMIT}/src/data/"
)

# Arquivo -> número de registros esperado (valores publicados para a base original)
ARQUIVOS = {
    "olist_orders_dataset.csv": 99441,
    "olist_order_items_dataset.csv": 112650,
    "olist_order_payments_dataset.csv": 103886,
    "olist_order_reviews_dataset.csv": 99224,
    "olist_customers_dataset.csv": 99441,
    "olist_products_dataset.csv": 32951,
    "olist_sellers_dataset.csv": 3095,
    "product_category_name_translation.csv": 71,
}

SEED = 42
ALPHA = 0.05
