import sys
import os

from pipeline.database import setup_database
from pipeline.ingest   import ingest_csv, ingest_single_row, ingest_uploaded_csv
from pipeline.bronze   import build_bronze
from pipeline.silver   import build_silver
from pipeline.gold     import build_gold

def run_full_pipeline():
    """
    Runs the complete pipeline from CSV to Gold.
    Called on app startup to load initial data.
    """
    print("=" * 50)
    print("FULL PIPELINE STARTING")
    print("=" * 50)

    print("\n[1/5] Setting up database...")
    setup_database()

    print("\n[2/5] Ingesting CSV...")
    rows = ingest_csv()

    print("\n[3/5] Building Bronze layer...")
    build_bronze()

    print("\n[4/5] Building Silver layer...")
    build_silver()

    print("\n[5/5] Building Gold layer...")
    build_gold()

    print("\n" + "=" * 50)
    print("PIPELINE COMPLETE")
    print("=" * 50)
    return rows


def run_single_row_pipeline(row_dict):
    """
    Called when user submits Streamlit form.
    Takes one row as dict, runs it through all layers.
    Returns row_id of the new record.
    """
    print("\n--- Single row pipeline starting ---")

    print("  [1/4] Ingesting single row...")
    row_id = ingest_single_row(row_dict)

    print("  [2/4] Updating Bronze...")
    build_bronze()

    print("  [3/4] Updating Silver...")
    build_silver()

    print("  [4/4] Updating Gold...")
    build_gold()

    print(f"  Single row pipeline complete — row_id: {row_id}")
    return row_id


def run_uploaded_csv_pipeline(df_upload):
    """
    Called when user uploads a CSV through Streamlit.
    Runs all uploaded rows through the full pipeline.
    """
    print("\n--- Uploaded CSV pipeline starting ---")

    print(f"  [1/4] Ingesting {len(df_upload)} uploaded rows...")
    ingest_uploaded_csv(df_upload)

    print("  [2/4] Updating Bronze...")
    build_bronze()

    print("  [3/4] Updating Silver...")
    build_silver()

    print("  [4/4] Updating Gold...")
    build_gold()

    print("  Uploaded CSV pipeline complete.")


def get_stats():
    """
    Returns key statistics from Gold table.
    Used by Streamlit dashboard to show live numbers.
    """
    import sqlite3
    import pandas as pd

    conn  = sqlite3.connect('data/insurance.db')

    total      = conn.execute('SELECT COUNT(*) FROM gold').fetchone()[0]
    claims     = conn.execute('SELECT COUNT(*) FROM gold WHERE OUTCOME=1').fetchone()[0]
    high_risk  = conn.execute('SELECT COUNT(*) FROM gold WHERE is_high_risk=1').fetchone()[0]
    violations = conn.execute('SELECT COUNT(*) FROM gold WHERE has_violations=1').fetchone()[0]
    avg_credit = conn.execute('SELECT AVG(CREDIT_SCORE) FROM gold').fetchone()[0]
    avg_miles  = conn.execute('SELECT AVG(ANNUAL_MILEAGE) FROM gold').fetchone()[0]

    conn.close()

    return {
        'total'       : total,
        'claims'      : claims,
        'claim_rate'  : round(claims / total * 100, 1) if total > 0 else 0,
        'high_risk'   : high_risk,
        'violations'  : violations,
        'avg_credit'  : round(avg_credit, 3) if avg_credit else 0,
        'avg_miles'   : round(avg_miles, 0)  if avg_miles  else 0,
    }


if __name__ == '__main__':
    run_full_pipeline()

    print("\nLive stats from Gold table:")
    stats = get_stats()
    for key, val in stats.items():
        print(f"  {key:15s}: {val}")