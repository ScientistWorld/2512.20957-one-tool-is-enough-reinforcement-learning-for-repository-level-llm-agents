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
EVAL_PUBLIC_MANIFEST = BENCHMARK_DIR / "manifest_eval_public.json"
EVAL_LABELS = BENCHMARK_DIR / "labels_eval.json"
PRO_MANIFEST = BENCHMARK_DIR / "manifest_pro.json"
PRO_PUBLIC_MANIFEST = BENCHMARK_DIR / "manifest_pro_public.json"
PRO_LABELS = BENCHMARK_DIR / "labels_pro.json"
PRO_SAMPLE_IDS = {"search_stale_badge", "report_printable_header"}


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
    {
        "id": "receipt_loyalty_status",
        "split": "eval",
        "issue": (
            "Receipt labels are missing loyalty status after formatting, even "
            "though premium customers should be marked before the receipt text is rendered."
        ),
        "entry_file": "tests/test_receipt.py",
        "entry_function": "test_premium_receipt_label",
        "gold": ["crm/normalization.py::normalize_customer"],
        "files": {
            "tests/test_receipt.py": """
from crm.receipts import build_receipt


def test_premium_receipt_label():
    customer = {\"name\": \"Ada\", \"tier\": \"premium\"}
    assert \"premium\" in build_receipt(customer)
""",
            "crm/receipts.py": """
from crm.normalization import normalize_customer
from crm.labels import loyalty_label
from crm.rendering import format_receipt


def build_receipt(customer):
    normalized = normalize_customer(customer)
    label = loyalty_label(normalized)
    return format_receipt(label)
""",
            "crm/normalization.py": """
def normalize_customer(customer):
    return {\"name\": customer[\"name\"].title()}
""",
            "crm/labels.py": """
def loyalty_label(customer):
    return customer.get(\"tier\", \"standard\")
""",
            "crm/rendering.py": """
def format_receipt(label):
    return f\"Receipt: {label}\"
""",
        },
    },
    {
        "id": "search_stale_badge",
        "split": "eval",
        "issue": (
            "Search previews show stale ranking badges when sorting by score; "
            "the badge renderer looks correct but the index snapshot is reused."
        ),
        "entry_file": "tests/test_search.py",
        "entry_function": "test_badge_refreshes",
        "gold": ["search/cache.py::load_index"],
        "files": {
            "tests/test_search.py": """
from search.preview import build_preview


def test_badge_refreshes():
    assert build_preview(\"python\")[0][\"badge\"] == \"fresh\"
""",
            "search/preview.py": """
from search.cache import load_index
from search.rank import rank_results
from search.badges import render_badge


def build_preview(query):
    index = load_index(query)
    ranked = rank_results(index)
    return [{\"badge\": render_badge(item)} for item in ranked]
""",
            "search/cache.py": """
def load_index(query):
    return [{\"query\": query, \"version\": \"stale\"}]
""",
            "search/rank.py": """
def rank_results(items):
    return sorted(items, key=lambda item: item[\"query\"])
""",
            "search/badges.py": """
def render_badge(item):
    return \"fresh\" if item.get(\"version\") == \"fresh\" else \"stale\"
""",
        },
    },
    {
        "id": "report_printable_header",
        "split": "eval",
        "issue": (
            "Exported reports use the wrong printable header after CSV conversion; "
            "the printable header branch is selected, but the rows lack the title field."
        ),
        "entry_file": "tests/test_reports.py",
        "entry_function": "test_printable_header",
        "gold": ["reports/source.py::load_rows"],
        "files": {
            "tests/test_reports.py": """
from reports.export import export_report


def test_printable_header():
    assert export_report(printable=True).startswith(\"Quarterly\")
""",
            "reports/export.py": """
from reports.source import load_rows
from reports.csv import convert_csv
from reports.headers import printable_header


def export_report(printable=False):
    rows = load_rows()
    csv_text = convert_csv(rows)
    header = printable_header(rows) if printable else \"Report\"
    return header + \"\\n\" + csv_text
""",
            "reports/source.py": """
def load_rows():
    return [{\"name\": \"revenue\", \"value\": 10}]
""",
            "reports/csv.py": """
def convert_csv(rows):
    return \"\\n\".join(row[\"name\"] for row in rows)
""",
            "reports/headers.py": """
def printable_header(rows):
    return rows[0].get(\"title\", \"Report\")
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
    eval_labels = {}
    for sample in SAMPLES:
        repo_dir = tmp_repos / sample["id"]
        for rel_path, source in sample["files"].items():
            path = repo_dir / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source.strip() + "\n", encoding="utf-8")
        item = {
            "id": sample["id"],
            "split": sample["split"],
            "repo_dir": str((REPOS_DIR / sample["id"]).relative_to(ROOT)),
            "issue": sample["issue"],
            "entry_file": sample["entry_file"],
            "entry_function": sample["entry_function"],
            "gold": sample["gold"],
        }
        manifest.append(item)
        if sample["split"] == "eval":
            eval_labels[sample["id"]] = sample["gold"]

    (tmp_dir / "manifest.json").write_text(json.dumps({"samples": manifest}, indent=2) + "\n", encoding="utf-8")
    (tmp_dir / "manifest_train.json").write_text(
        json.dumps({"samples": [sample for sample in manifest if sample["split"] == "train"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    (tmp_dir / "manifest_eval.json").write_text(
        json.dumps({"samples": [sample for sample in manifest if sample["split"] == "eval"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    public_eval = []
    for sample in manifest:
        if sample["split"] != "eval":
            continue
        item = dict(sample)
        item.pop("gold", None)
        public_eval.append(item)
    (tmp_dir / "manifest_eval_public.json").write_text(
        json.dumps({"samples": public_eval}, indent=2) + "\n",
        encoding="utf-8",
    )
    (tmp_dir / "labels_eval.json").write_text(
        json.dumps({"labels": eval_labels}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    pro_manifest = [sample for sample in manifest if sample["id"] in PRO_SAMPLE_IDS]
    pro_public = []
    pro_labels = {}
    for sample in pro_manifest:
        pro_labels[sample["id"]] = sample["gold"]
        item = dict(sample)
        item.pop("gold", None)
        pro_public.append(item)
    (tmp_dir / "manifest_pro.json").write_text(
        json.dumps({"samples": pro_manifest}, indent=2) + "\n",
        encoding="utf-8",
    )
    (tmp_dir / "manifest_pro_public.json").write_text(
        json.dumps({"samples": pro_public}, indent=2) + "\n",
        encoding="utf-8",
    )
    (tmp_dir / "labels_pro.json").write_text(
        json.dumps({"labels": pro_labels}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if BENCHMARK_DIR.exists():
        shutil.rmtree(BENCHMARK_DIR)
    tmp_dir.rename(BENCHMARK_DIR)


if __name__ == "__main__":
    materialize()
    print(f"Wrote {len(SAMPLES)} samples to {BENCHMARK_DIR}")
