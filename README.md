Polars Engine Studio (Python)

A lightweight, Polars-inspired lazy query engine and optimizer in Python. Features an Expression AST, LazyFrame logical planner with projection & filter pushdown, SQLite WAL persistence with deterministic seeding, and optional Rust-backed polars acceleration.

✨ Features

Expression AST (Expr): Composable, immutable expressions supporting column selection (col), literals (lit), arithmetic, comparisons, boolean logic (&, |), conditional branching (when), aliases (.alias()), and aggregations (mean, sum_, count_).

Logical Query Optimizer (QueryOptimizer): Automatically rewrites LazyFrame plans before execution:

Projection Pushdown: Inspects referenced columns across select, filter, and group_by nodes so only required columns are read from SQLite.

Filter Pushdown: Pushes predicates down toward the scan layer to reduce rows processed by downstream operators.

Query Plan Inspector (.explain()): Prints the optimized logical plan tree before collecting results.

SQLite WAL Storage & Seeding (SQLiteStore): Configures SQLite in WAL mode with indexed telemetry_ticks and idempotently seeds deterministic benchmark rows.

Zero-Dependency Fallback + CSV Export: Runs out of the box using only Python's standard library, with clean CSV export via export_rows_csv.

Optional Native Polars Bridge: Automatically detects and leverages polars when installed for Rust-backed DataFrame processing.

🚀 Quick Start

1. Run with Python Standard Library (Zero Installs)

python polars_engine_studio.py


2. Optional Native Polars Acceleration

pip install polars pyarrow
python polars_engine_studio.py


🧠 How It Works

LazyFrame API (scan_sqlite -> filter -> group_by / select)
        │
        ▼
  LogicalPlan AST
        │
        ▼
  QueryOptimizer (Projection Pushdown + Filter Pushdown)
        │
        ▼
  Execution Engine (Columnar Fallback / Native Polars Bridge)
        │
        ▼
  CSV Export / JSON Output / Polars DataFrame


Example Query

from polars_engine_studio import SQLiteStore, LazyFrame, col, count_, mean, sum_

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

print(lf.explain())   # Inspect the optimized logical plan
results = lf.collect()


Sample Optimized Plan

->GROUP_BY {'keys': ['symbol', 'regime'], 'aggs': [...]}
  ->FILTER {'predicate': ...}
    ->SCAN_SQLITE {'columns': ['id', 'latency_ms', 'price', 'regime', 'symbol', 'venue', 'volume']}


📁 Project Structure

.
├── polars_engine_studio.py   # Expression AST, SQLite WAL store, optimizer & engine
├── polars_engine.db          # Auto-generated SQLite WAL database on first run
├── polars_summary.csv        # Auto-generated CSV summary export
└── README.md                 # Project documentation


📄 License

This project is open source and available under the MIT License.
