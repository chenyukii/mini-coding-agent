"""Multi-file Python repository bug-fix benchmark (12 tasks on a 9-file repo).

Includes 8 single-module defects and 4 coupled multi-file defects. Each task
materializes a clean 9-file Python package + pytest suite verified to FAIL
before agent intervention.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RepoBugTask:
    task_id: str
    title: str
    description: str
    files: dict[str, str]


# Base 9-file Order & Workflow package (clean reference implementation)
_BASE_FILES: dict[str, str] = {
    "commerce/__init__.py": "",
    "commerce/models.py": '''"""Domain models for orders, line items, and ledger entries."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LineItem:
    sku: str
    unit_price_cents: int
    quantity: int
    tax_exempt: bool = False
    category: str = "general"


@dataclass
class Coupon:
    code: str
    percent_off: float = 0.0
    fixed_cents_off: int = 0
    min_subtotal_cents: int = 0
    applicable_categories: tuple[str, ...] = ()


@dataclass
class Order:
    order_id: str
    items: list[LineItem]
    coupons: list[Coupon] = field(default_factory=list)
    tax_rate: float = 0.08
    currency: str = "USD"
''',
    "commerce/pricing.py": '''"""Subtotal and discount calculation helpers."""

from __future__ import annotations

from commerce.models import Coupon, LineItem


def compute_line_subtotal(item: LineItem) -> int:
    if item.quantity < 0 or item.unit_price_cents < 0:
        raise ValueError("Quantity and unit price must be non-negative.")
    return item.unit_price_cents * item.quantity


def compute_order_subtotal(items: list[LineItem]) -> int:
    return sum(compute_line_subtotal(it) for it in items)


def compute_coupon_discount(items: list[LineItem], coupons: list[Coupon]) -> int:
    """Apply fixed discounts before percentage discounts, respecting min_subtotal and categories."""
    subtotal = compute_order_subtotal(items)
    total_discount = 0
    remaining = subtotal

    # Apply fixed-amount coupons first, then percentage coupons on remaining amount
    fixed_coupons = [c for c in coupons if c.fixed_cents_off > 0]
    pct_coupons = [c for c in coupons if c.percent_off > 0]

    for coupon in fixed_coupons:
        eligible = _eligible_subtotal(items, coupon)
        if subtotal < coupon.min_subtotal_cents or eligible <= 0:
            continue
        applied = min(coupon.fixed_cents_off, eligible, remaining)
        total_discount += applied
        remaining -= applied

    for coupon in pct_coupons:
        eligible = _eligible_subtotal(items, coupon)
        if subtotal < coupon.min_subtotal_cents or eligible <= 0:
            continue
        base = min(eligible, remaining)
        applied = int(round(base * (coupon.percent_off / 100.0)))
        applied = min(applied, remaining)
        total_discount += applied
        remaining -= applied

    return total_discount


def _eligible_subtotal(items: list[LineItem], coupon: Coupon) -> int:
    if not coupon.applicable_categories:
        return compute_order_subtotal(items)
    return sum(
        compute_line_subtotal(it)
        for it in items
        if it.category in coupon.applicable_categories
    )
''',
    "commerce/tax.py": '''"""Tax computation with proportional discount allocation across taxable items."""

from __future__ import annotations

from commerce.models import LineItem
from commerce.pricing import compute_line_subtotal, compute_order_subtotal


def compute_tax_cents(items: list[LineItem], discount_cents: int, tax_rate: float) -> int:
    """Compute tax only on non-exempt items after proportional discount allocation."""
    if tax_rate <= 0:
        return 0
    subtotal = compute_order_subtotal(items)
    if subtotal <= 0:
        return 0
    taxable_subtotal = sum(compute_line_subtotal(it) for it in items if not it.tax_exempt)
    if taxable_subtotal <= 0:
        return 0
    taxable_share = taxable_subtotal / subtotal
    taxable_after_discount = max(taxable_subtotal - discount_cents * taxable_share, 0.0)
    return int(round(taxable_after_discount * tax_rate))
''',
    "commerce/inventory.py": '''"""In-memory inventory store with atomic batch reservation."""

from __future__ import annotations

from commerce.models import LineItem


class OutOfStockError(RuntimeError):
    """Raised when requested quantity exceeds available stock."""


class InventoryStore:
    def __init__(self, initial_stock: dict[str, int]) -> None:
        self._stock: dict[str, int] = dict(initial_stock)

    def available(self, sku: str) -> int:
        return self._stock.get(sku, 0)

    def reserve_batch(self, items: list[LineItem]) -> None:
        """Atomically reserve all items; on shortage, leave all stock unchanged."""
        needed: dict[str, int] = {}
        for item in items:
            needed[item.sku] = needed.get(item.sku, 0) + item.quantity
        for sku, qty in needed.items():
            if self.available(sku) < qty:
                raise OutOfStockError(f"Insufficient stock for {sku}: need {qty}, have {self.available(sku)}")
        for sku, qty in needed.items():
            self._stock[sku] = self._stock.get(sku, 0) - qty
''',
    "commerce/ledger.py": '''"""Append-only double-entry ledger with idempotent posting."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LedgerEntry:
    tx_id: str
    account: str
    amount_cents: int


class Ledger:
    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []
        self._seen_tx: set[str] = set()

    def record_sale(self, tx_id: str, total_cents: int, tax_cents: int) -> bool:
        """Record a sale idempotently. Returns False if tx_id was already recorded."""
        if tx_id in self._seen_tx:
            return False
        self._seen_tx.add(tx_id)
        net_revenue = total_cents - tax_cents
        self._entries.append(LedgerEntry(tx_id=tx_id, account="cash", amount_cents=total_cents))
        self._entries.append(LedgerEntry(tx_id=tx_id, account="revenue", amount_cents=-net_revenue))
        if tax_cents:
            self._entries.append(LedgerEntry(tx_id=tx_id, account="tax_payable", amount_cents=-tax_cents))
        return True

    def balance(self, account: str) -> int:
        return sum(e.amount_cents for e in self._entries if e.account == account)

    def is_balanced(self) -> bool:
        return sum(e.amount_cents for e in self._entries) == 0
''',
    "commerce/scheduler.py": '''"""DAG task scheduler with cycle detection and deterministic priority ordering."""

from __future__ import annotations

import heapq


class CycleError(ValueError):
    """Raised when a task dependency graph contains a cycle."""


def schedule_tasks(dependencies: dict[str, list[str]], priorities: dict[str, int] | None = None) -> list[str]:
    """Return topological order breaking ties by lowest priority number, then task name."""
    prio = priorities or {}
    nodes: set[str] = set(dependencies.keys())
    for deps in dependencies.values():
        nodes.update(deps)

    in_degree: dict[str, int] = {n: 0 for n in nodes}
    dependents: dict[str, list[str]] = {n: [] for n in nodes}

    for task, deps in dependencies.items():
        for dep in set(deps):
            dependents[dep].append(task)
            in_degree[task] += 1

    heap: list[tuple[int, str]] = [
        (prio.get(n, 0), n) for n in nodes if in_degree[n] == 0
    ]
    heapq.heapify(heap)

    order: list[str] = []
    while heap:
        _, current = heapq.heappop(heap)
        order.append(current)
        for nxt in dependents[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                heapq.heappush(heap, (prio.get(nxt, 0), nxt))

    if len(order) != len(nodes):
        raise CycleError("Dependency graph contains a cycle.")
    return order
''',
    "commerce/parser.py": '''"""Invoice line parser supporting quoted fields and currency normalization."""

from __future__ import annotations

import csv
import io

from commerce.models import LineItem


def parse_invoice_csv(text: str) -> list[LineItem]:
    """Parse CSV rows: sku,unit_price_dollars,quantity,tax_exempt,category."""
    reader = csv.DictReader(io.StringIO(text.strip()))
    items: list[LineItem] = []
    for row in reader:
        sku = (row["sku"] or "").strip()
        raw_price = (row["unit_price_dollars"] or "0").strip().lstrip("$").replace(",", "")
        price_cents = int(round(float(raw_price) * 100))
        qty = int((row["quantity"] or "0").strip())
        tax_exempt = (row.get("tax_exempt") or "false").strip().lower() in ("true", "1", "yes")
        category = (row.get("category") or "general").strip() or "general"
        items.append(
            LineItem(
                sku=sku,
                unit_price_cents=price_cents,
                quantity=qty,
                tax_exempt=tax_exempt,
                category=category,
            )
        )
    return items
''',
    "commerce/service.py": '''"""High-level CheckoutService orchestrating pricing, tax, inventory, and ledger."""

from __future__ import annotations

from dataclasses import dataclass

from commerce.inventory import InventoryStore
from commerce.ledger import Ledger
from commerce.models import Order
from commerce.pricing import compute_coupon_discount, compute_order_subtotal
from commerce.tax import compute_tax_cents


@dataclass(frozen=True)
class Receipt:
    order_id: str
    subtotal_cents: int
    discount_cents: int
    tax_cents: int
    total_cents: int


class CheckoutService:
    def __init__(self, inventory: InventoryStore, ledger: Ledger) -> None:
        self.inventory = inventory
        self.ledger = ledger

    def checkout(self, order: Order) -> Receipt:
        subtotal = compute_order_subtotal(order.items)
        discount = compute_coupon_discount(order.items, order.coupons)
        tax = compute_tax_cents(order.items, discount, order.tax_rate)
        total = max(subtotal - discount, 0) + tax

        self.inventory.reserve_batch(order.items)
        self.ledger.record_sale(order.order_id, total_cents=total, tax_cents=tax)
        return Receipt(
            order_id=order.order_id,
            subtotal_cents=subtotal,
            discount_cents=discount,
            tax_cents=tax,
            total_cents=total,
        )
''',
    "tests/test_commerce.py": '''"""Integration and unit tests across the commerce package."""

from __future__ import annotations

import pytest

from commerce.inventory import InventoryStore, OutOfStockError
from commerce.ledger import Ledger
from commerce.models import Coupon, LineItem, Order
from commerce.parser import parse_invoice_csv
from commerce.pricing import compute_coupon_discount
from commerce.scheduler import CycleError, schedule_tasks
from commerce.service import CheckoutService
from commerce.tax import compute_tax_cents


def test_coupon_stacking_fixed_before_percent() -> None:
    items = [LineItem(sku="A", unit_price_cents=10000, quantity=1)]
    coupons = [
        Coupon(code="PCT10", percent_off=10.0),
        Coupon(code="FIX20", fixed_cents_off=2000),
    ]
    # Fixed $20 off first -> $80 remaining -> 10% off $80 = $8 -> total discount $28 (2800c)
    assert compute_coupon_discount(items, coupons) == 2800


def test_coupon_category_and_min_subtotal() -> None:
    items = [
        LineItem(sku="B1", unit_price_cents=3000, quantity=1, category="books"),
        LineItem(sku="E1", unit_price_cents=7000, quantity=1, category="electronics"),
    ]
    coupons = [
        Coupon(code="BOOKS50", percent_off=50.0, min_subtotal_cents=5000, applicable_categories=("books",)),
    ]
    # Order subtotal is 10000 >= 5000, eligible books subtotal is 3000 -> 50% = 1500
    assert compute_coupon_discount(items, coupons) == 1500


def test_tax_excludes_exempt_items_with_proportional_discount() -> None:
    items = [
        LineItem(sku="FOOD", unit_price_cents=5000, quantity=1, tax_exempt=True),
        LineItem(sku="MUG", unit_price_cents=5000, quantity=1, tax_exempt=False),
    ]
    # Total 10000, discount 2000 -> taxable share 50% -> taxable after discount = 4000 -> 10% tax = 400
    assert compute_tax_cents(items, discount_cents=2000, tax_rate=0.10) == 400


def test_inventory_atomic_rollback_on_second_item_shortage() -> None:
    inv = InventoryStore({"A": 5, "B": 1})
    items = [
        LineItem(sku="A", unit_price_cents=100, quantity=3),
        LineItem(sku="B", unit_price_cents=100, quantity=2),
    ]
    with pytest.raises(OutOfStockError):
        inv.reserve_batch(items)
    # Item A must NOT have been deducted when item B failed
    assert inv.available("A") == 5
    assert inv.available("B") == 1


def test_inventory_duplicate_sku_in_same_order() -> None:
    inv = InventoryStore({"A": 3})
    items = [
        LineItem(sku="A", unit_price_cents=100, quantity=2),
        LineItem(sku="A", unit_price_cents=100, quantity=2),
    ]
    with pytest.raises(OutOfStockError):
        inv.reserve_batch(items)
    assert inv.available("A") == 3


def test_ledger_idempotent_and_balanced() -> None:
    ledger = Ledger()
    assert ledger.record_sale("ord-1", total_cents=1080, tax_cents=80) is True
    assert ledger.record_sale("ord-1", total_cents=1080, tax_cents=80) is False
    assert ledger.balance("cash") == 1080
    assert ledger.balance("revenue") == -1000
    assert ledger.balance("tax_payable") == -80
    assert ledger.is_balanced()


def test_scheduler_priority_and_cycle_detection() -> None:
    deps = {"deploy": ["build", "lint"], "build": ["install"], "lint": ["install"]}
    order = schedule_tasks(deps, priorities={"lint": 1, "build": 5})
    assert order == ["install", "lint", "build", "deploy"]

    with pytest.raises(CycleError):
        schedule_tasks({"a": ["b"], "b": ["a"]})


def test_parse_invoice_csv_with_currency_commas_and_quotes() -> None:
    raw = (
        'sku,unit_price_dollars,quantity,tax_exempt,category\n'
        'LAPTOP,"$1,299.99",1,false,electronics\n'
        'APPLE,$1.50,4,yes,food\n'
    )
    items = parse_invoice_csv(raw)
    assert len(items) == 2
    assert items[0].unit_price_cents == 129999
    assert items[0].tax_exempt is False
    assert items[1].unit_price_cents == 150
    assert items[1].tax_exempt is True


def test_checkout_service_end_to_end() -> None:
    inv = InventoryStore({"MUG": 10, "FOOD": 10})
    ledger = Ledger()
    svc = CheckoutService(inv, ledger)
    order = Order(
        order_id="o-42",
        items=[
            LineItem(sku="MUG", unit_price_cents=5000, quantity=1, tax_exempt=False),
            LineItem(sku="FOOD", unit_price_cents=5000, quantity=1, tax_exempt=True),
        ],
        coupons=[Coupon(code="FIX20", fixed_cents_off=2000)],
        tax_rate=0.10,
    )
    receipt = svc.checkout(order)
    assert receipt.subtotal_cents == 10000
    assert receipt.discount_cents == 2000
    assert receipt.tax_cents == 400
    assert receipt.total_cents == 8400
    assert ledger.is_balanced()
    assert inv.available("MUG") == 9
''',
}


def _mutate(file_key: str, old: str, new: str) -> dict[str, str]:
    files = dict(_BASE_FILES)
    assert old in files[file_key], f"Mutation target not found in {file_key}"
    files[file_key] = files[file_key].replace(old, new, 1)
    return files


def _mutate_many(mutations: list[tuple[str, str, str]]) -> dict[str, str]:
    files = dict(_BASE_FILES)
    for file_key, old, new in mutations:
        assert old in files[file_key], f"Mutation target not found in {file_key}"
        files[file_key] = files[file_key].replace(old, new, 1)
    return files


def build_repo_tasks() -> list[RepoBugTask]:
    """Return 12 realistic bug-fix tasks (8 single-module + 4 multi-file) on the 9-file repo."""
    return [
        RepoBugTask(
            task_id="repo_01_coupon_order",
            title="Coupons applied in input order instead of fixed-before-percent",
            description=(
                "When an order has both a fixed-amount coupon and a percentage coupon, "
                "percentage coupons passed first are applied before fixed coupons, over-discounting "
                "the order. Fix the discount calculation so fixed coupons always apply before percentage coupons."
            ),
            files=_mutate(
                "commerce/pricing.py",
                "    fixed_coupons = [c for c in coupons if c.fixed_cents_off > 0]\n"
                "    pct_coupons = [c for c in coupons if c.percent_off > 0]\n\n"
                "    for coupon in fixed_coupons:\n"
                "        eligible = _eligible_subtotal(items, coupon)\n"
                "        if subtotal < coupon.min_subtotal_cents or eligible <= 0:\n"
                "            continue\n"
                "        applied = min(coupon.fixed_cents_off, eligible, remaining)\n"
                "        total_discount += applied\n"
                "        remaining -= applied\n\n"
                "    for coupon in pct_coupons:\n"
                "        eligible = _eligible_subtotal(items, coupon)\n"
                "        if subtotal < coupon.min_subtotal_cents or eligible <= 0:\n"
                "            continue\n"
                "        base = min(eligible, remaining)\n"
                "        applied = int(round(base * (coupon.percent_off / 100.0)))\n"
                "        applied = min(applied, remaining)\n"
                "        total_discount += applied\n"
                "        remaining -= applied",
                "    for coupon in coupons:\n"
                "        eligible = _eligible_subtotal(items, coupon)\n"
                "        if subtotal < coupon.min_subtotal_cents or eligible <= 0:\n"
                "            continue\n"
                "        if coupon.fixed_cents_off > 0:\n"
                "            applied = min(coupon.fixed_cents_off, eligible, remaining)\n"
                "        else:\n"
                "            applied = int(round(min(eligible, remaining) * (coupon.percent_off / 100.0)))\n"
                "        applied = min(applied, remaining)\n"
                "        total_discount += applied\n"
                "        remaining -= applied",
            ),
        ),
        RepoBugTask(
            task_id="repo_02_tax_exempt_leak",
            title="Tax calculation charges tax on tax-exempt items",
            description=(
                "Checkout receipts are overcharging sales tax when an order mixes tax-exempt "
                "(e.g. food) and taxable items alongside a discount. Ensure tax-exempt items are "
                "excluded and order discounts are allocated proportionally to taxable items."
            ),
            files=_mutate(
                "commerce/tax.py",
                "    taxable_subtotal = sum(compute_line_subtotal(it) for it in items if not it.tax_exempt)\n"
                "    if taxable_subtotal <= 0:\n"
                "        return 0\n"
                "    taxable_share = taxable_subtotal / subtotal\n"
                "    taxable_after_discount = max(taxable_subtotal - discount_cents * taxable_share, 0.0)\n"
                "    return int(round(taxable_after_discount * tax_rate))",
                "    net_total = max(subtotal - discount_cents, 0)\n"
                "    return int(round(net_total * tax_rate))",
            ),
        ),
        RepoBugTask(
            task_id="repo_03_inventory_partial_deduct",
            title="Inventory batch reservation mutates stock before validating all items",
            description=(
                "If a multi-item order fails due to insufficient stock on a later item (or duplicate SKUs "
                "exceeding total stock), earlier items remain deducted from inventory. Make batch reservation atomic."
            ),
            files=_mutate(
                "commerce/inventory.py",
                "        needed: dict[str, int] = {}\n"
                "        for item in items:\n"
                "            needed[item.sku] = needed.get(item.sku, 0) + item.quantity\n"
                "        for sku, qty in needed.items():\n"
                "            if self.available(sku) < qty:\n"
                "                raise OutOfStockError(f\"Insufficient stock for {sku}: need {qty}, have {self.available(sku)}\")\n"
                "        for sku, qty in needed.items():\n"
                "            self._stock[sku] = self._stock.get(sku, 0) - qty",
                "        for item in items:\n"
                "            if self.available(item.sku) < item.quantity:\n"
                "                raise OutOfStockError(f\"Insufficient stock for {item.sku}\")\n"
                "            self._stock[item.sku] = self._stock.get(item.sku, 0) - item.quantity",
            ),
        ),
        RepoBugTask(
            task_id="repo_04_ledger_idempotency",
            title="Ledger double-posts repeated transaction IDs and unbalances tax",
            description=(
                "Retrying record_sale with the same tx_id posts duplicate entries instead of returning False, "
                "and revenue is recorded using total_cents instead of net revenue (total - tax), breaking double-entry balance."
            ),
            files=_mutate(
                "commerce/ledger.py",
                "        if tx_id in self._seen_tx:\n"
                "            return False\n"
                "        self._seen_tx.add(tx_id)\n"
                "        net_revenue = total_cents - tax_cents",
                "        net_revenue = total_cents",
            ),
        ),
        RepoBugTask(
            task_id="repo_05_scheduler_priority_and_cycle",
            title="DAG scheduler ignores task priorities and silently drops cyclic nodes",
            description=(
                "schedule_tasks returns incomplete results instead of raising CycleError on cyclic graphs, "
                "and does not break ties by task priority (lowest priority value first)."
            ),
            files=_mutate(
                "commerce/scheduler.py",
                "    heap: list[tuple[int, str]] = [\n"
                "        (prio.get(n, 0), n) for n in nodes if in_degree[n] == 0\n"
                "    ]\n"
                "    heapq.heapify(heap)\n\n"
                "    order: list[str] = []\n"
                "    while heap:\n"
                "        _, current = heapq.heappop(heap)\n"
                "        order.append(current)\n"
                "        for nxt in dependents[current]:\n"
                "            in_degree[nxt] -= 1\n"
                "            if in_degree[nxt] == 0:\n"
                "                heapq.heappush(heap, (prio.get(nxt, 0), nxt))\n\n"
                "    if len(order) != len(nodes):\n"
                "        raise CycleError(\"Dependency graph contains a cycle.\")",
                "    queue = sorted(n for n in nodes if in_degree[n] == 0)\n"
                "    order: list[str] = []\n"
                "    while queue:\n"
                "        current = queue.pop(0)\n"
                "        order.append(current)\n"
                "        for nxt in dependents[current]:\n"
                "            in_degree[nxt] -= 1\n"
                "            if in_degree[nxt] == 0:\n"
                "                queue.append(nxt)",
            ),
        ),
        RepoBugTask(
            task_id="repo_06_csv_currency_quotes",
            title="Invoice CSV parser breaks on quoted prices with commas and 'yes' tax_exempt",
            description=(
                "parse_invoice_csv crashes or produces wrong values when prices contain thousands commas "
                "like '\"$1,299.99\"' or when tax_exempt is 'yes'. Fix CSV parsing."
            ),
            files=_mutate(
                "commerce/parser.py",
                "    reader = csv.DictReader(io.StringIO(text.strip()))\n"
                "    items: list[LineItem] = []\n"
                "    for row in reader:\n"
                "        sku = (row[\"sku\"] or \"\").strip()\n"
                "        raw_price = (row[\"unit_price_dollars\"] or \"0\").strip().lstrip(\"$\").replace(\",\", \"\")\n"
                "        price_cents = int(round(float(raw_price) * 100))\n"
                "        qty = int((row[\"quantity\"] or \"0\").strip())\n"
                "        tax_exempt = (row.get(\"tax_exempt\") or \"false\").strip().lower() in (\"true\", \"1\", \"yes\")\n"
                "        category = (row.get(\"category\") or \"general\").strip() or \"general\"",
                "    lines = text.strip().splitlines()\n"
                "    headers = [h.strip() for h in lines[0].split(\",\")]\n"
                "    items: list[LineItem] = []\n"
                "    for line in lines[1:]:\n"
                "        row = dict(zip(headers, line.split(\",\")))\n"
                "        sku = row[\"sku\"].strip()\n"
                "        raw_price = row[\"unit_price_dollars\"].strip().lstrip(\"$\")\n"
                "        price_cents = int(float(raw_price) * 100)\n"
                "        qty = int(row[\"quantity\"].strip())\n"
                "        tax_exempt = row.get(\"tax_exempt\", \"\").strip().lower() == \"true\"\n"
                "        category = row.get(\"category\", \"general\").strip() or \"general\"",
            ),
        ),
        RepoBugTask(
            task_id="repo_07_min_subtotal_check",
            title="Category coupon checks eligible category subtotal against min_subtotal instead of order subtotal",
            description=(
                "A category-restricted coupon with min_subtotal_cents fails to apply even when the full "
                "order subtotal meets the threshold, because min_subtotal is checked against only the category subtotal."
            ),
            files=_mutate(
                "commerce/pricing.py",
                "        if subtotal < coupon.min_subtotal_cents or eligible <= 0:\n"
                "            continue\n"
                "        base = min(eligible, remaining)",
                "        if eligible < coupon.min_subtotal_cents or eligible <= 0:\n"
                "            continue\n"
                "        base = min(eligible, remaining)",
            ),
        ),
        RepoBugTask(
            task_id="repo_08_checkout_total_formula",
            title="CheckoutService computes tax on pre-discount total and omits tax from receipt total",
            description=(
                "CheckoutService.checkout produces wrong tax and total_cents when a coupon is applied, "
                "and records the wrong cash amount in the ledger. Fix the checkout orchestration."
            ),
            files=_mutate(
                "commerce/service.py",
                "        tax = compute_tax_cents(order.items, discount, order.tax_rate)\n"
                "        total = max(subtotal - discount, 0) + tax",
                "        tax = compute_tax_cents(order.items, 0, order.tax_rate)\n"
                "        total = max(subtotal - discount, 0)",
            ),
        ),
        RepoBugTask(
            task_id="repo_09_coupled_inventory_and_service",
            title="Checkout posts ledger sale before inventory check and inventory deducts partially",
            description=(
                "When checkout fails due to insufficient inventory on a multi-item order, "
                "earlier items are still deducted from InventoryStore AND CheckoutService still "
                "records a sale in the Ledger. Fix both modules so failed checkouts leave inventory "
                "and ledger completely unchanged."
            ),
            files=_mutate_many(
                [
                    (
                        "commerce/inventory.py",
                        "        needed: dict[str, int] = {}\n"
                        "        for item in items:\n"
                        "            needed[item.sku] = needed.get(item.sku, 0) + item.quantity\n"
                        "        for sku, qty in needed.items():\n"
                        "            if self.available(sku) < qty:\n"
                        "                raise OutOfStockError(f\"Insufficient stock for {sku}: need {qty}, have {self.available(sku)}\")\n"
                        "        for sku, qty in needed.items():\n"
                        "            self._stock[sku] = self._stock.get(sku, 0) - qty",
                        "        for item in items:\n"
                        "            if self.available(item.sku) < item.quantity:\n"
                        "                raise OutOfStockError(f\"Insufficient stock for {item.sku}\")\n"
                        "            self._stock[item.sku] = self._stock.get(item.sku, 0) - item.quantity",
                    ),
                    (
                        "commerce/service.py",
                        "        self.inventory.reserve_batch(order.items)\n"
                        "        self.ledger.record_sale(order.order_id, total_cents=total, tax_cents=tax)",
                        "        self.ledger.record_sale(order.order_id, total_cents=total, tax_cents=tax)\n"
                        "        self.inventory.reserve_batch(order.items)",
                    ),
                    (
                        "tests/test_commerce.py",
                        "    assert inv.available(\"MUG\") == 9\n",
                        "    assert inv.available(\"MUG\") == 9\n\n\n"
                        "def test_checkout_out_of_stock_leaves_ledger_and_inventory_clean() -> None:\n"
                        "    inv = InventoryStore({\"MUG\": 5, \"FOOD\": 1})\n"
                        "    ledger = Ledger()\n"
                        "    svc = CheckoutService(inv, ledger)\n"
                        "    order = Order(\n"
                        "        order_id=\"o-fail\",\n"
                        "        items=[\n"
                        "            LineItem(sku=\"MUG\", unit_price_cents=1000, quantity=2),\n"
                        "            LineItem(sku=\"FOOD\", unit_price_cents=1000, quantity=3),\n"
                        "        ],\n"
                        "    )\n"
                        "    with pytest.raises(OutOfStockError):\n"
                        "        svc.checkout(order)\n"
                        "    assert inv.available(\"MUG\") == 5\n"
                        "    assert ledger.balance(\"cash\") == 0\n",
                    ),
                ]
            ),
        ),
        RepoBugTask(
            task_id="repo_10_coupled_pricing_and_tax",
            title="Coupled coupon ordering bug in pricing.py and tax-exempt leak in tax.py",
            description=(
                "Orders with stacked fixed+percentage coupons and mixed tax-exempt/taxable items "
                "produce wrong discounts and wrong tax. Fix both pricing.py (apply fixed coupons "
                "before percentage coupons) and tax.py (exclude tax-exempt items and allocate "
                "discounts proportionally)."
            ),
            files=_mutate_many(
                [
                    (
                        "commerce/pricing.py",
                        "    fixed_coupons = [c for c in coupons if c.fixed_cents_off > 0]\n"
                        "    pct_coupons = [c for c in coupons if c.percent_off > 0]\n\n"
                        "    for coupon in fixed_coupons:\n"
                        "        eligible = _eligible_subtotal(items, coupon)\n"
                        "        if subtotal < coupon.min_subtotal_cents or eligible <= 0:\n"
                        "            continue\n"
                        "        applied = min(coupon.fixed_cents_off, eligible, remaining)\n"
                        "        total_discount += applied\n"
                        "        remaining -= applied\n\n"
                        "    for coupon in pct_coupons:\n"
                        "        eligible = _eligible_subtotal(items, coupon)\n"
                        "        if subtotal < coupon.min_subtotal_cents or eligible <= 0:\n"
                        "            continue\n"
                        "        base = min(eligible, remaining)\n"
                        "        applied = int(round(base * (coupon.percent_off / 100.0)))\n"
                        "        applied = min(applied, remaining)\n"
                        "        total_discount += applied\n"
                        "        remaining -= applied",
                        "    for coupon in coupons:\n"
                        "        eligible = _eligible_subtotal(items, coupon)\n"
                        "        if subtotal < coupon.min_subtotal_cents or eligible <= 0:\n"
                        "            continue\n"
                        "        if coupon.fixed_cents_off > 0:\n"
                        "            applied = min(coupon.fixed_cents_off, eligible, remaining)\n"
                        "        else:\n"
                        "            applied = int(round(min(eligible, remaining) * (coupon.percent_off / 100.0)))\n"
                        "        applied = min(applied, remaining)\n"
                        "        total_discount += applied\n"
                        "        remaining -= applied",
                    ),
                    (
                        "commerce/tax.py",
                        "    taxable_subtotal = sum(compute_line_subtotal(it) for it in items if not it.tax_exempt)\n"
                        "    if taxable_subtotal <= 0:\n"
                        "        return 0\n"
                        "    taxable_share = taxable_subtotal / subtotal\n"
                        "    taxable_after_discount = max(taxable_subtotal - discount_cents * taxable_share, 0.0)\n"
                        "    return int(round(taxable_after_discount * tax_rate))",
                        "    net_total = max(subtotal - discount_cents, 0)\n"
                        "    return int(round(net_total * tax_rate))",
                    ),
                ]
            ),
        ),
        RepoBugTask(
            task_id="repo_11_coupled_ledger_and_service",
            title="Coupled ledger balance/idempotency bug and service checkout tax omission",
            description=(
                "CheckoutService omits tax from total_cents and passes 0 discount to tax computation, "
                "while Ledger double-posts retried tx_ids and misbooks revenue as total_cents instead of "
                "net revenue. Fix both commerce/service.py and commerce/ledger.py."
            ),
            files=_mutate_many(
                [
                    (
                        "commerce/ledger.py",
                        "        if tx_id in self._seen_tx:\n"
                        "            return False\n"
                        "        self._seen_tx.add(tx_id)\n"
                        "        net_revenue = total_cents - tax_cents",
                        "        net_revenue = total_cents",
                    ),
                    (
                        "commerce/service.py",
                        "        tax = compute_tax_cents(order.items, discount, order.tax_rate)\n"
                        "        total = max(subtotal - discount, 0) + tax",
                        "        tax = compute_tax_cents(order.items, 0, order.tax_rate)\n"
                        "        total = max(subtotal - discount, 0)",
                    ),
                ]
            ),
        ),
        RepoBugTask(
            task_id="repo_12_coupled_parser_and_scheduler",
            title="Coupled CSV currency parsing bug and DAG scheduler priority/cycle bug",
            description=(
                "Invoice CSV parsing fails on quoted currency values with commas and 'yes' tax_exempt, "
                "and the DAG task scheduler ignores priority tie-breaking and fails to raise CycleError. "
                "Fix both commerce/parser.py and commerce/scheduler.py."
            ),
            files=_mutate_many(
                [
                    (
                        "commerce/parser.py",
                        "    reader = csv.DictReader(io.StringIO(text.strip()))\n"
                        "    items: list[LineItem] = []\n"
                        "    for row in reader:\n"
                        "        sku = (row[\"sku\"] or \"\").strip()\n"
                        "        raw_price = (row[\"unit_price_dollars\"] or \"0\").strip().lstrip(\"$\").replace(\",\", \"\")\n"
                        "        price_cents = int(round(float(raw_price) * 100))\n"
                        "        qty = int((row[\"quantity\"] or \"0\").strip())\n"
                        "        tax_exempt = (row.get(\"tax_exempt\") or \"false\").strip().lower() in (\"true\", \"1\", \"yes\")\n"
                        "        category = (row.get(\"category\") or \"general\").strip() or \"general\"",
                        "    lines = text.strip().splitlines()\n"
                        "    headers = [h.strip() for h in lines[0].split(\",\")]\n"
                        "    items: list[LineItem] = []\n"
                        "    for line in lines[1:]:\n"
                        "        row = dict(zip(headers, line.split(\",\")))\n"
                        "        sku = row[\"sku\"].strip()\n"
                        "        raw_price = row[\"unit_price_dollars\"].strip().lstrip(\"$\")\n"
                        "        price_cents = int(float(raw_price) * 100)\n"
                        "        qty = int(row[\"quantity\"].strip())\n"
                        "        tax_exempt = row.get(\"tax_exempt\", \"\").strip().lower() == \"true\"\n"
                        "        category = row.get(\"category\", \"general\").strip() or \"general\"",
                    ),
                    (
                        "commerce/scheduler.py",
                        "    heap: list[tuple[int, str]] = [\n"
                        "        (prio.get(n, 0), n) for n in nodes if in_degree[n] == 0\n"
                        "    ]\n"
                        "    heapq.heapify(heap)\n\n"
                        "    order: list[str] = []\n"
                        "    while heap:\n"
                        "        _, current = heapq.heappop(heap)\n"
                        "        order.append(current)\n"
                        "        for nxt in dependents[current]:\n"
                        "            in_degree[nxt] -= 1\n"
                        "            if in_degree[nxt] == 0:\n"
                        "                heapq.heappush(heap, (prio.get(nxt, 0), nxt))\n\n"
                        "    if len(order) != len(nodes):\n"
                        "        raise CycleError(\"Dependency graph contains a cycle.\")",
                        "    queue = sorted(n for n in nodes if in_degree[n] == 0)\n"
                        "    order: list[str] = []\n"
                        "    while queue:\n"
                        "        current = queue.pop(0)\n"
                        "        order.append(current)\n"
                        "        for nxt in dependents[current]:\n"
                        "            in_degree[nxt] -= 1\n"
                        "            if in_degree[nxt] == 0:\n"
                        "                queue.append(nxt)",
                    ),
                ]
            ),
        ),
    ]


def materialize_task(task: RepoBugTask, dest: Path) -> None:
    for rel, content in task.files.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
