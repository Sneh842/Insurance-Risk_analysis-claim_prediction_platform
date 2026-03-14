

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.database import get_conn, log_run
import pandas as pd

def build_bronze():
    conn = get_conn()
    df_raw = pd.read_sql("SELECT * FROM raw_policies", conn)
    df_exists = pd.read_sql("SELECT row_id FROM bronze", conn)
    existing_ids = set(df_exists["row_id"].tolist())
    df_new = df_raw[~df_raw["row_id"].isin(existing_ids)].copy()

    if len(df_new) == 0:
        print("  Bronze already up to date.")
        conn.close()
        return 0

    df_new.to_sql("bronze", conn, if_exists="append", index=False)
    pd.read_sql("SELECT * FROM bronze", conn).to_csv(
        "data/bronze/bronze_data.csv", index=False
    )
    total = conn.execute("SELECT COUNT(*) FROM bronze").fetchone()[0]
    conn.commit()
    conn.close()
    log_run(source="bronze", rows_added=len(df_new))
    print(f"  Bronze updated � added {len(df_new)} rows, total {total} rows.")
    return len(df_new)


if __name__ == "__main__":
    print("=" * 45)
    print("BRONZE � raw_policies to bronze table")
    print("=" * 45)
    build_bronze()
