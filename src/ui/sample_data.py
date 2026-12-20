"""Helpers for the bundled synthetic sample dataset."""

from __future__ import annotations

from pathlib import Path

SAMPLE_DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "sample" / "ecommerce_sales_sample.csv"
SAMPLE_DATASET_NAME = "ecommerce_sales_sample.csv"
SAMPLE_DATASET_SEPARATOR = ","
SAMPLE_DATASET_DESCRIPTION = (
    "Synthetic e-commerce sales dataset (5,000 rows) with realistic European orders, "
    "intentional data-quality issues, and EUR financial metrics."
)

SAMPLE_DATASET_ASSUMPTIONS = [
    "The dataset is synthetic and contains no real personal information.",
    "Orders cover 24 months from January 2024 to December 2025.",
    "Currency is EUR; discounts are fractions (for example 0.10 for 10%).",
    "For non-cancelled orders, revenue = quantity * unit_price * (1 - discount) and profit = revenue - quantity * unit_cost.",
    "For cancelled orders, recognized revenue and profit are set to 0.00.",
    "About 1% of each of four selected non-financial fields is missing (50 cells per field); repeat customers keep consistent attributes, and exactly 25 rows are intentional duplicates.",
]

SAMPLE_COLUMN_DEFINITIONS: dict[str, str] = {
    "order_id": "Unique synthetic order identifier.",
    "order_date": "Order date in YYYY-MM-DD format (2024-01-01 to 2025-12-31).",
    "customer_id": "Synthetic repeat-customer identifier with consistent attributes.",
    "customer_segment": "Customer segment: Consumer, Corporate, or Home Office.",
    "country": "European country for the order.",
    "city": "City matching the selected country.",
    "category": "Product category.",
    "product_name": "Product name within the category.",
    "quantity": "Number of units ordered.",
    "unit_price": "List price per unit in EUR.",
    "unit_cost": "Estimated cost per unit in EUR.",
    "discount": "Discount fraction applied to the order line.",
    "revenue": "Recognized revenue in EUR (0.00 for cancelled orders).",
    "profit": "Recognized profit in EUR (0.00 for cancelled orders).",
    "payment_method": "Payment method used for the order.",
    "order_status": "Order status: Delivered, Shipped, Processing, or Cancelled.",
}


def get_sample_dataset_path() -> Path:
    """Return the path to the bundled sample dataset."""
    return SAMPLE_DATASET_PATH
