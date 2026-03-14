# fmt: off
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# fmt: on

import pandas as pd
import sqlite3
from datetime import datetime
from pipeline.database import get_conn, setup_database

MOTOR_CSV = 'data/raw/motor_data14-2018.csv'

def setup_motor_table():
    """Create motor_policies table in the database."""
    conn = get_conn()
    conn.execute('''
        CREATE TABLE IF NOT EXISTS motor_policies (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            SEX               INTEGER,
            INSR_BEGIN        TEXT,
            INSR_END          TEXT,
            EFFECTIVE_YR      TEXT,
            INSR_TYPE         INTEGER,
            INSURED_VALUE     REAL,
            PREMIUM           REAL,
            OBJECT_ID         INTEGER,
            PROD_YEAR         REAL,
            SEATS_NUM         REAL,
            CARRYING_CAPACITY REAL,
            TYPE_VEHICLE      TEXT,
            CCM_TON           REAL,
            MAKE              TEXT,
            USAGE             TEXT,
            CLAIM_PAID        REAL,
            HAS_CLAIM         INTEGER,
            ingested_at       TEXT
        )
    ''')
    conn.commit()
    conn.close()
    print("  motor_policies table ready.")

def ingest_motor_csv():
    """
    Load motor_data14-2018.csv into motor_policies table.
    Cleans and enriches the data before inserting.
    Only runs if table is empty — safe to call multiple times.
    """
    setup_database()
    setup_motor_table()

    conn  = get_conn()
    count = conn.execute(
        'SELECT COUNT(*) FROM motor_policies'
    ).fetchone()[0]
    conn.close()

    if count > 0:
        print(f"  motor_policies already has {count:,} rows. Skipping.")
        return 0

    print(f"  Reading {MOTOR_CSV}...")
    df = pd.read_csv(MOTOR_CSV)
    print(f"  Raw rows loaded : {len(df):,}")

    # ── CLEAN ─────────────────────────────────────────
    # Fill missing values
    df['PREMIUM']           = pd.to_numeric(df['PREMIUM'],           errors='coerce').fillna(df['PREMIUM'].median())
    df['PROD_YEAR']         = pd.to_numeric(df['PROD_YEAR'],         errors='coerce').fillna(df['PROD_YEAR'].median())
    df['SEATS_NUM']         = pd.to_numeric(df['SEATS_NUM'],         errors='coerce').fillna(4)
    df['CARRYING_CAPACITY'] = pd.to_numeric(df['CARRYING_CAPACITY'], errors='coerce').fillna(0)
    df['CCM_TON']           = pd.to_numeric(df['CCM_TON'],           errors='coerce').fillna(df['CCM_TON'].median())
    df['INSURED_VALUE']     = pd.to_numeric(df['INSURED_VALUE'],     errors='coerce').fillna(df['INSURED_VALUE'].median())
    df['CLAIM_PAID']        = pd.to_numeric(df['CLAIM_PAID'],        errors='coerce').fillna(0)
    df['MAKE']              = df['MAKE'].fillna('UNKNOWN').str.strip().str.upper()
    df['TYPE_VEHICLE']      = df['TYPE_VEHICLE'].str.strip()
    df['USAGE']             = df['USAGE'].str.strip()

    # Add binary claim flag — 1 if any claim was paid
    df['HAS_CLAIM']   = (df['CLAIM_PAID'] > 0).astype(int)
    df['ingested_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # Remove extreme outliers in CLAIM_PAID
    q99 = df['CLAIM_PAID'].quantile(0.99)
    df  = df[df['CLAIM_PAID'] <= q99].copy()

    print(f"  After cleaning   : {len(df):,} rows")
    print(f"  Rows with claims : {df['HAS_CLAIM'].sum():,}")

    # ── INSERT IN CHUNKS (file is large 500k rows) ────
    print("  Inserting into database in chunks...")
    conn       = get_conn()
    chunk_size = 50000
    total      = 0

    for i in range(0, len(df), chunk_size):
        chunk = df.iloc[i:i+chunk_size]
        chunk.to_sql(
            'motor_policies', conn,
            if_exists='append', index=False
        )
        total += len(chunk)
        print(f"  Inserted {total:,} / {len(df):,} rows...")

    conn.commit()
    conn.close()

    print(f"\n  motor_policies table loaded: {total:,} rows")
    return total

def get_motor_stats():
    """Quick stats from motor_policies for dashboard."""
    conn = get_conn()

    total    = conn.execute('SELECT COUNT(*) FROM motor_policies').fetchone()[0]
    claims   = conn.execute('SELECT COUNT(*) FROM motor_policies WHERE HAS_CLAIM=1').fetchone()[0]
    avg_prem = conn.execute('SELECT AVG(PREMIUM) FROM motor_policies').fetchone()[0]
    avg_val  = conn.execute('SELECT AVG(INSURED_VALUE) FROM motor_policies').fetchone()[0]

    conn.close()
    return {
        'total_policies' : total,
        'total_claims'   : claims,
        'claim_rate'     : round(claims/total*100, 1) if total > 0 else 0,
        'avg_premium'    : round(avg_prem, 2) if avg_prem else 0,
        'avg_insured_val': round(avg_val, 2)  if avg_val  else 0,
    }

if __name__ == '__main__':
    print("=" * 50)
    print("MOTOR DATA INGESTION")
    print("=" * 50)
    rows = ingest_motor_csv()

    if rows > 0:
        print("\nMotor data stats:")
        stats = get_motor_stats()
        for k, v in stats.items():
            print(f"  {k:20s}: {v}")