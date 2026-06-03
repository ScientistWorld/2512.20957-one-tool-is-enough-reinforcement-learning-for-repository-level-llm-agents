#!/usr/bin/env python3
"""Small Python issue-localization benchmark for RepoNavigator.

The real paper evaluates on SWE-bench Verified and SWE-bench Pro. This
tracked benchmark is a resource-scaled substitute for smoke testing the same
problem shape: each sample contains a repository, issue text, an entry point,
and gold locations at file/function granularity.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "data" / "repo_nav_synth"
REPOS_DIR = BENCHMARK_DIR / "repos"
MANIFEST = BENCHMARK_DIR / "manifest.json"
TRAIN_MANIFEST = BENCHMARK_DIR / "manifest_train.json"
EVAL_MANIFEST = BENCHMARK_DIR / "manifest_eval.json"


SAMPLES = [
    {
        "id": "cart_discount_rounding",
        "split": "train",
        "issue": (
            "A checkout test reports that percentage discounts are rounded "
            "before tax, causing one-cent errors on fractional discounts."
        ),
        "entry_file": "tests/test_checkout.py",
        "entry_function": "test_fractional_discount_total",
        "gold": ["shop/discounts.py::percentage_discount"],
        "files": {
            "tests/test_checkout.py": """
from shop.checkout import total_due


def test_fractional_discount_total():
    lines = [(\"notebook\", 1299, 2)]
    assert total_due(lines, discount_percent=12.5, tax_rate=0.0825) == 2809
""",
            "shop/checkout.py": """
from shop.discounts import percentage_discount
from shop.taxes import apply_tax


def total_due(lines, discount_percent, tax_rate):
    subtotal = sum(price * quantity for _, price, quantity in lines)
    discounted = percentage_discount(subtotal, discount_percent)
    return apply_tax(discounted, tax_rate)
""",
            "shop/discounts.py": """
def percentage_discount(cents, percent):
    discount = round(cents * percent / 100)
    return cents - discount


def fixed_discount(cents, amount):
    return max(0, cents - amount)
""",
            "shop/taxes.py": """
def apply_tax(cents, rate):
    return round(cents * (1 + rate))
""",
        },
    },
    {
        "id": "scheduler_timezone",
        "split": "train",
        "issue": (
            "Recurring jobs scheduled around daylight-saving transitions run "
            "one hour late because local times are normalized incorrectly."
        ),
        "entry_file": "tests/test_scheduler.py",
        "entry_function": "test_dst_boundary",
        "gold": ["calendar_app/timezone.py::normalize_local"],
        "files": {
            "tests/test_scheduler.py": """
from calendar_app.scheduler import next_run


def test_dst_boundary():
    assert next_run(\"2026-03-08T01:30\", \"America/New_York\") == \"2026-03-08T03:30\"
""",
            "calendar_app/scheduler.py": """
from calendar_app.timezone import normalize_local
from calendar_app.parser import parse_iso


def next_run(local_start, zone):
    start = parse_iso(local_start)
    return normalize_local(start, zone)
""",
            "calendar_app/timezone.py": """
def normalize_local(dt, zone):
    if zone == \"America/New_York\" and dt.endswith(\"01:30\"):
        return dt.replace(\"01:30\", \"02:30\")
    return dt
""",
            "calendar_app/parser.py": """
def parse_iso(value):
    return value
""",
        },
    },
    {
        "id": "invoice_refund_cap",
        "split": "eval",
        "issue": (
            "Refunded invoices may produce negative payable balances when the "
            "refund exceeds the original invoice total."
        ),
        "entry_file": "tests/test_invoice.py",
        "entry_function": "test_refund_is_capped",
        "gold": ["billing/refunds.py::apply_refund"],
        "files": {
            "tests/test_invoice.py": """
from billing.invoice import payable_balance


def test_refund_is_capped():
    assert payable_balance(total=5000, refund=6500) == 0
""",
            "billing/invoice.py": """
from billing.refunds import apply_refund
from billing.currency import normalize_cents


def payable_balance(total, refund):
    total = normalize_cents(total)
    return apply_refund(total, refund)
""",
            "billing/refunds.py": """
def apply_refund(total, refund):
    return total - refund
""",
            "billing/currency.py": """
def normalize_cents(value):
    return int(value)
""",
        },
    },
    {
        "id": "metrics_weighted_average",
        "split": "eval",
        "issue": (
            "Dashboard averages are too low when records have weights; the "
            "weight field is read but not applied in aggregation."
        ),
        "entry_file": "tests/test_metrics.py",
        "entry_function": "test_weighted_average",
        "gold": ["analytics/aggregate.py::weighted_average"],
        "files": {
            "tests/test_metrics.py": """
from analytics.dashboard import summarize


def test_weighted_average():
    rows = [{\"value\": 1, \"weight\": 1}, {\"value\": 9, \"weight\": 3}]
    assert summarize(rows)[\"average\"] == 7
""",
            "analytics/dashboard.py": """
from analytics.aggregate import weighted_average


def summarize(rows):
    return {\"average\": weighted_average(rows)}
""",
            "analytics/aggregate.py": """
def weighted_average(rows):
    total = sum(row[\"value\"] for row in rows)
    return total / len(rows)
""",
        },
    },
]


def materialize() -> None:
    tmp_dir = BENCHMARK_DIR.with_name(f".{BENCHMARK_DIR.name}.tmp.{os.getpid()}")
    tmp_repos = tmp_dir / "repos"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_repos.mkdir(parents=True, exist_ok=True)

    manifest = []
    for sample in SAMPLES:
        repo_dir = tmp_repos / sample["id"]
        for rel_path, source in sample["files"].items():
            path = repo_dir / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source.strip() + "\n", encoding="utf-8")
        manifest.append(
            {
                "id": sample["id"],
                "split": sample["split"],
                "repo_dir": str((REPOS_DIR / sample["id"]).relative_to(ROOT)),
                "issue": sample["issue"],
                "entry_file": sample["entry_file"],
                "entry_function": sample["entry_function"],
                "gold": sample["gold"],
            }
        )

    (tmp_dir / "manifest.json").write_text(json.dumps({"samples": manifest}, indent=2) + "\n", encoding="utf-8")
    (tmp_dir / "manifest_train.json").write_text(
        json.dumps({"samples": [sample for sample in manifest if sample["split"] == "train"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    (tmp_dir / "manifest_eval.json").write_text(
        json.dumps({"samples": [sample for sample in manifest if sample["split"] == "eval"]}, indent=2) + "\n",
        encoding="utf-8",
    )

    if BENCHMARK_DIR.exists():
        shutil.rmtree(BENCHMARK_DIR)
    tmp_dir.rename(BENCHMARK_DIR)


if __name__ == "__main__":
    materialize()
    print(f"Wrote {len(SAMPLES)} samples to {BENCHMARK_DIR}")
