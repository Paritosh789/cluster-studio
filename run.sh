#!/bin/bash
set -e

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

echo "=== Step 1: Dependencies already installed via Docker ==="

echo ""
# Check if user has provided their own companies.db with the required table
if python - <<'EOF'
import sqlite3, sys
try:
    conn = sqlite3.connect("companies.db")
    conn.execute("SELECT 1 FROM company_names LIMIT 1")
    conn.close()
    sys.exit(0)
except Exception:
    sys.exit(1)
EOF
then
    echo "=== Step 2: Detected user-provided companies.db — skipping data generation ==="
else
    echo "=== Step 2: No data found — generating 20k sample company rows ==="
    python generate_companies.py
fi

echo ""
echo "=== Step 3: Clustering by raw_name ==="
python cluster_companies.py

echo ""
echo "=== Done. Results saved to companies.db (table: company_clusters) ==="
