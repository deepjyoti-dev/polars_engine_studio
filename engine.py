from __future__ import annotations

import csv
import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable


# ---------------------------------------------------------------------------
# 1. Expression AST (Polars-inspired)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Expr:
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    alias_name: str | None = None

    def alias(self, name: str) -> "Expr":
        return Expr(kind=self.kind, payload=self.payload, alias_name=name)

    def _binop(self, op: str, other: "Expr | Any") -> "Expr":
        rhs = other if isinstance(other, Expr) else lit(other)
        return Expr(kind="binop", payload={"op": op, "left": self, "right": rhs})

    def __add__(self, other: Any) -> "Expr": return self._binop("+", other)
    def __sub__(self, other: Any) -> "Expr": return self._binop("-", other)
    def __mul__(self, other: Any) -> "Expr": return self._binop("*", other)
    def __truediv__(self, other: Any) -> "Expr": return self._binop("/", other)
    def __gt__(self, other: Any) -> "Expr": return self._binop(">", other)
    def __lt__(self, other: Any) -> "Expr": return self._binop("<", other)
    def __ge__(self, other: Any) -> "Expr": return self._binop(">=", other)
    def __le__(self, other: Any) -> "Expr": return self._binop("<=", other)
    def __eq__(self, other: Any) -> "Expr": return self._binop("==", other)  # type: ignore[override]
    def __and__(self, other: Any) -> "Expr": return self._binop("and", other)
    def __or__(self, other: Any) -> "Expr": return self._binop("or", other)

    def over(self, partition_by: str | list[str]) -> "Expr":
        cols = [partition_by] if isinstance(partition_by, str) else list(partition_by)
        return Expr(kind="over", payload={"expr": self, "partition_by": cols}, alias_name=self.alias_name)

    def referenced_columns(self) -> set[str]:
        if self.kind == "col":
            return {self.payload["name"]}
        if self.kind == "binop":
            return self.payload["left"].referenced_columns() | self.payload["right"].referenced_columns()
        if self.kind in ("agg", "over"):
            inner = self.payload.get("expr")
            cols = inner.referenced_columns() if isinstance(inner, Expr) else set()
            for p in self.payload.get("partition_by", []):
                cols.add(p)
            return cols
        if self.kind == "when":
            return (
                self.payload["cond"].referenced_columns()
                | self.payload["then"].referenced_columns()
                | self.payload["otherwise"].referenced_columns()
            )
        return set()


def col(name: str) -> Expr:
    return Expr(kind="col", payload={"name": name})


def lit(value: Any) -> Expr:
    return Expr(kind="lit", payload={"value": value})


def when(cond: Expr, then_expr: Expr, otherwise_expr: Expr) -> Expr:
    return Expr(kind="when", payload={"cond": cond, "then": then_expr, "otherwise": otherwise_expr})


def mean(expr: Expr) -> Expr:
    return Expr(kind="agg", payload={"func": "mean", "expr": expr})


def sum_(expr: Expr) -> Expr:
    return Expr(kind="agg", payload={"func": "sum", "expr": expr})


def count_(name: str = "rows") -> Expr:
    return Expr(kind="agg", payload={"func": "count", "expr": col(name)})


# ---------------------------------------------------------------------------
# 2. SQLite WAL Persistence & Deterministic Seed Script
# ---------------------------------------------------------------------------

class SQLiteStore:
    def __init__(self, db_path: str | Path = "polars_engine.db") -> None:
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_pragmas()

    def _init_pragmas(self) -> None:
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA temp_store=MEMORY;")

    def migrate_and_seed(self, rows: int = 50_000) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_ticks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    venue TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    price REAL NOT NULL,
                    volume INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    regime TEXT NOT NULL
                );
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ticks_symbol_venue ON telemetry_ticks(symbol, venue);"
            )
            existing = self.conn.execute("SELECT COUNT(*) FROM telemetry_ticks").fetchone()[0]
            if existing >= rows:
                return

            venues = ["NSE", "BSE", "NASDAQ", "BINANCE"]
            symbols = ["NIFTY", "RELIANCE", "TCS", "BTC-USD", "NVDA"]
            regimes = ["TREND", "MEAN_REV", "VOL_SPIKE"]

            batch = []
            for i in range(existing, rows):
                venue = venues[i % len(venues)]
                symbol = symbols[(i * 3) % len(symbols)]
                base = 100.0 + ((i * 17) % 900) + ((i % 100) * 0.01)
                volume = 50 + ((i * 37) % 5000)
                latency = 0.4 + ((i * 13) % 45) * 0.15
                regime = regimes[(i // 7) % len(regimes)]
                batch.append((venue, symbol, round(base, 4), volume, round(latency, 3), regime))
                if len(batch) >= 5000:
                    self.conn.executemany(
                        """
                        INSERT INTO telemetry_ticks (venue, symbol, price, volume, latency_ms, regime)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        batch,
                    )
                    batch.clear()
            if batch:
                self.conn.executemany(
                    """
                    INSERT INTO telemetry_ticks (venue, symbol, price, volume, latency_ms, regime)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    batch,
                )

    def load_rows(self, columns: list[str] | None = None) -> list[dict[str, Any]]:
        col_sql = ", ".join(columns) if columns else "*"
        cur = self.conn.execute(f"SELECT {col_sql} FROM telemetry_ticks")
        return [dict(r) for r in cur.fetchall()]

    def close(self) -> None:
        self.conn.close()


# ---------------------------------------------------------------------------
# 3. Lazy Query Plan & Logical Optimizer
# ---------------------------------------------------------------------------

@dataclass
class LogicalPlan:
    op: str
    children: list["LogicalPlan"] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


class QueryOptimizer:
    """Applies projection pushdown and filter pushdown to LogicalPlans."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        plan = self._push_projections(plan, required=None)
        plan = self._push_filters(plan, predicates=[])
        return plan

    def _push_projections(self, plan: LogicalPlan, required: set[str] | None) -> LogicalPlan:
        if plan.op == "select":
            exprs: list[Expr] = plan.meta["exprs"]
            needed = set(required or set())
            for e in exprs:
                needed |= e.referenced_columns()
            child = self._push_projections(plan.children[0], needed)
            return LogicalPlan("select", [child], {"exprs": exprs})

        if plan.op == "filter":
            pred: Expr = plan.meta["predicate"]
            needed = set(required or set()) | pred.referenced_columns()
            child = self._push_projections(plan.children[0], needed)
            return LogicalPlan("filter", [child], {"predicate": pred})

        if plan.op == "group_by":
            keys: list[str] = plan.meta["keys"]
            aggs: list[Expr] = plan.meta["aggs"]
            needed = set(keys)
            for a in aggs:
                needed |= a.referenced_columns()
            child = self._push_projections(plan.children[0], needed)
            return LogicalPlan("group_by", [child], {"keys": keys, "aggs": aggs})

        if plan.op == "scan_sqlite":
            cols = sorted(required) if required else None
            return LogicalPlan("scan_sqlite", [], {"store": plan.meta["store"], "columns": cols})

        return LogicalPlan(
            plan.op,
            [self._push_projections(c, required) for c in plan.children],
            dict(plan.meta),
        )

    def _push_filters(self, plan: LogicalPlan, predicates: list[Expr]) -> LogicalPlan:
        if plan.op == "filter":
            return self._push_filters(plan.children[0], predicates + [plan.meta["predicate"]])

        if plan.op == "scan_sqlite":
            node = LogicalPlan("scan_sqlite", [], dict(plan.meta))
            for pred in predicates:
                node = LogicalPlan("filter", [node], {"predicate": pred})
            return node

        optimized_children = [self._push_filters(c, []) for c in plan.children]
        node = LogicalPlan(plan.op, optimized_children, dict(plan.meta))
        for pred in predicates:
            # Keep post-aggregation filters above group_by when they reference aliases
            node = LogicalPlan("filter", [node], {"predicate": pred})
        return node


# ---------------------------------------------------------------------------
# 4. LazyFrame API & Columnar Execution Engine
# ---------------------------------------------------------------------------

class LazyFrame:
    def __init__(self, plan: LogicalPlan) -> None:
        self.plan = plan

    @classmethod
    def scan_sqlite(cls, store: SQLiteStore) -> "LazyFrame":
        return cls(LogicalPlan("scan_sqlite", [], {"store": store, "columns": None}))

    def filter(self, predicate: Expr) -> "LazyFrame":
        return LazyFrame(LogicalPlan("filter", [self.plan], {"predicate": predicate}))

    def select(self, exprs: list[Expr]) -> "LazyFrame":
        return LazyFrame(LogicalPlan("select", [self.plan], {"exprs": exprs}))

    def group_by(self, keys: list[str], aggs: list[Expr]) -> "LazyFrame":
        return LazyFrame(LogicalPlan("group_by", [self.plan], {"keys": keys, "aggs": aggs}))

    def explain(self) -> str:
        optimized = QueryOptimizer().optimize(self.plan)
        lines: list[str] = []

        def walk(node: LogicalPlan, depth: int) -> None:
            indent = "  " * depth
            summary = {k: v for k, v in node.meta.items() if k != "store"}
            lines.append(f"{indent}->{node.op.upper()} {summary}")
            for child in node.children:
                walk(child, depth + 1)

        walk(optimized, 0)
        return "\n".join(lines)

    def collect(self) -> list[dict[str, Any]]:
        optimized = QueryOptimizer().optimize(self.plan)
        return self._eval(optimized)

    def _eval(self, node: LogicalPlan) -> list[dict[str, Any]]:
        if node.op == "scan_sqlite":
            store: SQLiteStore = node.meta["store"]
            cols: list[str] | None = node.meta.get("columns")
            return store.load_rows(cols)

        if node.op == "filter":
            rows = self._eval(node.children[0])
            pred: Expr = node.meta["predicate"]
            return [r for r in rows if bool(self._eval_expr(pred, r))]

        if node.op == "select":
            rows = self._eval(node.children[0])
            exprs: list[Expr] = node.meta["exprs"]
            out: list[dict[str, Any]] = []
            for r in rows:
                item: dict[str, Any] = {}
                for idx, e in enumerate(exprs):
                    name = e.alias_name or e.payload.get("name") or f"expr_{idx}"
                    item[name] = self._eval_expr(e, r)
                out.append(item)
            return out

        if node.op == "group_by":
            rows = self._eval(node.children[0])
            keys: list[str] = node.meta["keys"]
            aggs: list[Expr] = node.meta["aggs"]
            buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
            for r in rows:
                k = tuple(r.get(c) for c in keys)
                buckets.setdefault(k, []).append(r)

            out = []
            for k, grp in buckets.items():
                rec = {c: v for c, v in zip(keys, k)}
                for idx, a in enumerate(aggs):
                    func = a.payload["func"]
                    target_expr: Expr = a.payload["expr"]
                    vals = [self._eval_expr(target_expr, row) for row in grp]
                    out_name = a.alias_name or f"{func}_{idx}"
                    if func == "count":
                        rec[out_name] = len(grp)
                    elif func == "sum":
                        rec[out_name] = round(sum(float(v) for v in vals if v is not None), 4)
                    elif func == "mean":
                        nums = [float(v) for v in vals if v is not None]
                        rec[out_name] = round(sum(nums) / len(nums), 4) if nums else None
                out.append(rec)
            return out

        raise ValueError(f"Unsupported logical operator: {node.op}")

    def _eval_expr(self, expr: Expr, row: dict[str, Any]) -> Any:
        if expr.kind == "lit":
            return expr.payload["value"]
        if expr.kind == "col":
            return row.get(expr.payload["name"])
        if expr.kind == "when":
            cond = bool(self._eval_expr(expr.payload["cond"], row))
            branch = expr.payload["then"] if cond else expr.payload["otherwise"]
            return self._eval_expr(branch, row)
        if expr.kind == "binop":
            op = expr.payload["op"]
            lhs = self._eval_expr(expr.payload["left"], row)
            rhs = self._eval_expr(expr.payload["right"], row)
            ops: dict[str, Callable[[Any, Any], Any]] = {
                "+": lambda a, b: a + b,
                "-": lambda a, b: a - b,
                "*": lambda a, b: a * b,
                "/": lambda a, b: a / b if b != 0 else None,
                ">": lambda a, b: a > b,
                "<": lambda a, b: a < b,
                ">=": lambda a, b: a >= b,
                "<=": lambda a, b: a <= b,
                "==": lambda a, b: a == b,
                "and": lambda a, b: bool(a) and bool(b),
                "or": lambda a, b: bool(a) or bool(b),
            }
            return ops[op](lhs, rhs)
        raise ValueError(f"Unsupported expression kind: {expr.kind}")


# ---------------------------------------------------------------------------
# 5. Optional Native Polars Bridge (Export / Acceleration Check)
# ---------------------------------------------------------------------------

def export_rows_csv(rows: Iterable[dict[str, Any]], path: str | Path = "polars_summary.csv") -> Path:
    out_path = Path(path)
    materialized = list(rows)
    if not materialized:
        out_path.write_text("", encoding="utf-8")
        return out_path
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(materialized[0].keys()))
        writer.writeheader()
        writer.writerows(materialized)
    return out_path


def run_demo() -> None:
    store = SQLiteStore("polars_engine.db")
    store.migrate_and_seed(rows=25_000)

    lf = (
        LazyFrame.scan_sqlite(store)
        .filter((col("venue") == "NSE") & (col("latency_ms") < 5.0))
        .group_by(
            keys=["symbol", "regime"],
            aggs=[
                count_("id").alias("tick_count"),
                mean(col("price")).alias("avg_price"),
                sum_(col("volume")).alias("total_volume"),
            ],
        )
    )

    print("=== Optimized Query Plan ===")
    print(lf.explain())

    t0 = time.perf_counter()
    results = lf.collect()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"\n=== Executed {len(results)} groups in {elapsed_ms:.2f} ms ===")
    print(json.dumps(results[:6], indent=2))

    csv_path = export_rows_csv(results)
    print(f"\nExported summary to {csv_path}")

    try:
        import polars as pl  # type: ignore

        pl_df = pl.DataFrame(results)
        print("\n=== Native Polars Acceleration Active ===")
        print(pl_df.head(5))
    except ImportError:
        print("\nTip: `pip install polars` to enable Rust-backed DataFrame/Parquet acceleration.")

    store.close()


if __name__ == "__main__":
    run_demo()