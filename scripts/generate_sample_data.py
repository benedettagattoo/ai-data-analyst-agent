"""Generate the synthetic e-commerce sample dataset.

Run with:
    /opt/anaconda3/bin/conda run -n ai-analyst python scripts/generate_sample_data.py
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

RANDOM_SEED = 42
TOTAL_ROWS = 5_000
DUPLICATE_ROWS = 25
BASE_ROWS = TOTAL_ROWS - DUPLICATE_ROWS
START_DATE = date(2024, 1, 1)
END_DATE = date(2025, 12, 31)
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "sample" / "ecommerce_sales_sample.csv"

COLUMNS = [
    "order_id",
    "order_date",
    "customer_id",
    "customer_segment",
    "country",
    "city",
    "category",
    "product_name",
    "quantity",
    "unit_price",
    "unit_cost",
    "discount",
    "revenue",
    "profit",
    "payment_method",
    "order_status",
]

COUNTRY_CITIES = {
    "Germany": ["Berlin", "Munich", "Hamburg"],
    "France": ["Paris", "Lyon", "Marseille"],
    "Italy": ["Milan", "Rome", "Turin"],
    "Spain": ["Madrid", "Barcelona", "Valencia"],
    "Netherlands": ["Amsterdam", "Rotterdam", "Utrecht"],
}

SEGMENTS = ["Consumer", "Corporate", "Home Office"]
PAYMENT_METHODS = ["Credit Card", "PayPal", "Bank Transfer", "Digital Wallet"]
ORDER_STATUSES = ["Delivered", "Shipped", "Processing", "Cancelled"]
PRODUCTS: dict[str, list[tuple[str, float, float]]] = {
    "Electronics": [
        ("Wireless Mouse", 29.99, 18.0),
        ("USB-C Hub", 49.99, 28.0),
        ("Bluetooth Speaker", 79.99, 45.0),
        ("Mechanical Keyboard", 119.99, 72.0),
        ("27-inch Monitor", 289.99, 205.0),
    ],
    "Furniture": [
        ("Office Chair", 189.99, 120.0),
        ("Standing Desk", 399.99, 260.0),
        ("Bookshelf", 129.99, 78.0),
        ("Desk Lamp", 59.99, 32.0),
        ("Filing Cabinet", 159.99, 98.0),
    ],
    "Office Supplies": [
        ("Notebook Pack", 14.99, 6.5),
        ("Premium Pens Set", 19.99, 8.5),
        ("Printer Paper Bundle", 24.99, 12.0),
        ("Desk Organizer", 34.99, 16.0),
        ("Label Maker", 54.99, 31.0),
    ],
}


@dataclass(frozen=True)
class CustomerProfile:
    """Stable customer attributes used across repeat orders."""

    customer_id: str
    customer_segment: str
    country: str
    city: str
    preferred_payment_method: str


def _date_range(start: date, end: date) -> list[date]:
    days = (end - start).days
    return [start + timedelta(days=offset) for offset in range(days + 1)]


def _month_weight(order_date: date) -> float:
    weights = {
        1: 0.85,
        2: 0.82,
        3: 0.95,
        4: 0.98,
        5: 1.03,
        6: 1.08,
        7: 1.10,
        8: 1.02,
        9: 0.96,
        10: 1.05,
        11: 1.25,  # Black Friday / pre-holiday uplift
        12: 1.35,  # Holiday uplift
    }
    return weights[order_date.month]


def _weighted_dates(rng: random.Random, count: int) -> list[date]:
    all_dates = _date_range(START_DATE, END_DATE)
    weights = [_month_weight(day) for day in all_dates]
    return rng.choices(all_dates, weights=weights, k=count)


def _build_customers(rng: random.Random, count: int = 850) -> list[CustomerProfile]:
    customers: list[CustomerProfile] = []
    for index in range(1, count + 1):
        country = rng.choice(list(COUNTRY_CITIES.keys()))
        city = rng.choice(COUNTRY_CITIES[country])
        segment = rng.choices(SEGMENTS, weights=[0.58, 0.28, 0.14], k=1)[0]
        preferred_payment = rng.choices(
            PAYMENT_METHODS,
            weights=[0.46, 0.24, 0.18, 0.12],
            k=1,
        )[0]
        customers.append(
            CustomerProfile(
                customer_id=f"CUST-{index:04d}",
                customer_segment=segment,
                country=country,
                city=city,
                preferred_payment_method=preferred_payment,
            )
        )
    return customers


def _choose_discount(rng: random.Random, segment: str, category: str) -> float:
    if segment == "Corporate":
        options = [0.0, 0.05, 0.10, 0.15]
        weights = [0.25, 0.30, 0.30, 0.15]
    elif segment == "Home Office":
        options = [0.0, 0.05, 0.10]
        weights = [0.45, 0.35, 0.20]
    else:
        options = [0.0, 0.05, 0.10, 0.15, 0.20]
        weights = [0.35, 0.30, 0.20, 0.10, 0.05]

    if category == "Office Supplies":
        # Small-ticket items are discounted less aggressively.
        options = [value for value in options if value <= 0.10]
        weights = weights[: len(options)]
    return round(rng.choices(options, weights=weights, k=1)[0], 2)


def _choose_status(rng: random.Random, order_date: date) -> str:
    if order_date >= date(2025, 12, 15):
        return rng.choices(ORDER_STATUSES, weights=[0.45, 0.25, 0.25, 0.05], k=1)[0]
    return rng.choices(ORDER_STATUSES, weights=[0.82, 0.10, 0.04, 0.04], k=1)[0]


def _money(value: float | Decimal) -> float:
    """Round monetary values to two decimals using half-up rounding."""
    decimal_value = value if isinstance(value, Decimal) else Decimal(str(value))
    return float(decimal_value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _build_rows(rng: random.Random) -> list[dict[str, object]]:
    customers = _build_customers(rng)
    # Repeat customers: sample with replacement so many customers appear multiple times.
    customer_choices = rng.choices(customers, k=BASE_ROWS)
    dates = _weighted_dates(rng, BASE_ROWS)
    dates.sort()

    rows: list[dict[str, object]] = []
    for index, (order_date, customer) in enumerate(zip(dates, customer_choices, strict=True), start=1):
        category = rng.choices(
            list(PRODUCTS.keys()),
            weights=[0.36, 0.28, 0.36],
            k=1,
        )[0]
        product_name, base_price, base_cost = rng.choice(PRODUCTS[category])
        quantity = rng.choices([1, 2, 3, 4, 5, 6, 7, 8], weights=[18, 24, 20, 14, 10, 7, 4, 3], k=1)[0]

        # Small realistic price/cost variation by segment.
        segment_multiplier = {"Consumer": 1.0, "Corporate": 0.98, "Home Office": 1.02}[customer.customer_segment]
        unit_price = _money(base_price * segment_multiplier * rng.uniform(0.96, 1.04))
        unit_cost = _money(min(base_cost * rng.uniform(0.95, 1.05), unit_price * 0.9))
        discount = _choose_discount(rng, customer.customer_segment, category)
        status = _choose_status(rng, order_date)

        gross_revenue = Decimal(str(quantity)) * Decimal(str(unit_price)) * (Decimal("1") - Decimal(str(discount)))
        gross_profit = gross_revenue - (Decimal(str(quantity)) * Decimal(str(unit_cost)))
        recognized_revenue = _money(gross_revenue) if status != "Cancelled" else 0.0
        recognized_profit = _money(gross_profit) if status != "Cancelled" else 0.0

        payment_method = customer.preferred_payment_method
        if rng.random() < 0.12:
            payment_method = rng.choice(PAYMENT_METHODS)

        rows.append(
            {
                "order_id": 100000 + index,
                "order_date": order_date.isoformat(),
                "customer_id": customer.customer_id,
                "customer_segment": customer.customer_segment,
                "country": customer.country,
                "city": customer.city,
                "category": category,
                "product_name": product_name,
                "quantity": quantity,
                "unit_price": f"{unit_price:.2f}",
                "unit_cost": f"{unit_cost:.2f}",
                "discount": f"{discount:.2f}",
                "revenue": f"{recognized_revenue:.2f}",
                "profit": f"{recognized_profit:.2f}",
                "payment_method": payment_method,
                "order_status": status,
            }
        )

    _introduce_missing_values(rng, rows)
    _insert_exact_duplicates(rng, rows)
    return rows


def _introduce_missing_values(rng: random.Random, rows: list[dict[str, object]]) -> None:
    """Introduce ~1% missing cells in selected non-financial fields.

    Customer identity fields are only blanked for customers with a single
    order, so repeat customers keep consistent attributes. Order status and
    financial fields are excluded to preserve the documented revenue rules.
    """
    occurrence_counts: dict[str, int] = {}
    for row in rows:
        customer_id = str(row["customer_id"])
        occurrence_counts[customer_id] = occurrence_counts.get(customer_id, 0) + 1

    missing_per_column = 50  # 50 / 4,975 base rows ~= 1% for each selected field

    # Blank customer attributes for whole customers so a repeat customer never
    # appears with a value in one row and a missing value in another.
    customer_ids = list(occurrence_counts)
    rng.shuffle(customer_ids)
    for column in ["customer_segment", "city"]:
        selected_ids: set[str] = set()
        selected_rows = 0
        for customer_id in customer_ids:
            if selected_rows >= missing_per_column:
                break
            selected_ids.add(customer_id)
            selected_rows += occurrence_counts[customer_id]
        for row in rows:
            if str(row["customer_id"]) in selected_ids:
                row[column] = ""

    for column in ["category", "payment_method"]:
        for index in rng.sample(list(range(len(rows))), missing_per_column):
            rows[index][column] = ""


def _insert_exact_duplicates(rng: random.Random, rows: list[dict[str, object]]) -> None:
    """Insert exactly 25 duplicate rows, keeping total row count at 5,000."""
    duplicate_source_indexes = rng.sample(range(len(rows)), DUPLICATE_ROWS)
    duplicates = [dict(rows[index]) for index in duplicate_source_indexes]
    rows.extend(duplicates)
    rng.shuffle(rows)


def generate_dataset() -> list[dict[str, object]]:
    """Generate the full synthetic dataset."""
    rng = random.Random(RANDOM_SEED)
    rows = _build_rows(rng)
    # Stable ordering for readability.
    rows.sort(key=lambda row: (str(row["order_date"]), int(row["order_id"])))
    return rows


def write_csv(rows: list[dict[str, object]], output_path: Path = OUTPUT_PATH) -> Path:
    """Write dataset rows to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def main() -> None:
    """Generate and write the sample dataset."""
    rows = generate_dataset()
    path = write_csv(rows)
    print(f"Generated {len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
