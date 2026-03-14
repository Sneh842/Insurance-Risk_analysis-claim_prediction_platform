import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.database import get_conn, log_run
import pandas as pd


def build_silver():
    conn = get_conn()
    df_bronze = pd.read_sql("SELECT * FROM bronze", conn)
    df_exists = pd.read_sql("SELECT row_id FROM silver", conn)
    existing_ids = set(df_exists["row_id"].tolist())
    df_new = df_bronze[~df_bronze["row_id"].isin(existing_ids)].copy()

    if len(df_new) == 0:
        print("  Silver already up to date.")
        conn.close()
        return 0

    df_new["OUTCOME"]            = pd.to_numeric(df_new["OUTCOME"],            errors="coerce").fillna(0).astype(int)
    df_new["VEHICLE_OWNERSHIP"]  = pd.to_numeric(df_new["VEHICLE_OWNERSHIP"],  errors="coerce").fillna(1).astype(int)
    df_new["MARRIED"]            = pd.to_numeric(df_new["MARRIED"],            errors="coerce").fillna(0).astype(int)
    df_new["CHILDREN"]           = pd.to_numeric(df_new["CHILDREN"],           errors="coerce").fillna(0).astype(int)
    df_new["SPEEDING_VIOLATIONS"]= pd.to_numeric(df_new["SPEEDING_VIOLATIONS"],errors="coerce").fillna(0).astype(int)
    df_new["DUIS"]               = pd.to_numeric(df_new["DUIS"],               errors="coerce").fillna(0).astype(int)
    df_new["PAST_ACCIDENTS"]     = pd.to_numeric(df_new["PAST_ACCIDENTS"],     errors="coerce").fillna(0).astype(int)
    df_new["CREDIT_SCORE"]       = pd.to_numeric(df_new["CREDIT_SCORE"],       errors="coerce").fillna(df_bronze["CREDIT_SCORE"].median())
    df_new["ANNUAL_MILEAGE"]     = pd.to_numeric(df_new["ANNUAL_MILEAGE"],     errors="coerce").fillna(df_bronze["ANNUAL_MILEAGE"].median())

    for col in ["AGE","GENDER","RACE","DRIVING_EXPERIENCE","EDUCATION","INCOME","VEHICLE_TYPE","VEHICLE_YEAR"]:
        if col in df_new.columns:
            df_new[col] = df_new[col].astype(str).str.strip().str.lower()

    mean_m = df_bronze["ANNUAL_MILEAGE"].mean()
    std_m  = df_bronze["ANNUAL_MILEAGE"].std()
    df_new["mileage_outlier_flag"] = (
        (df_new["ANNUAL_MILEAGE"] < mean_m - 3 * std_m) |
        (df_new["ANNUAL_MILEAGE"] > mean_m + 3 * std_m)
    ).astype(int)

    df_new["basic_risk_score"] = (
        df_new["SPEEDING_VIOLATIONS"] * 2 +
        df_new["DUIS"]               * 4 +
        df_new["PAST_ACCIDENTS"]     * 3
    )

    silver_cols = [
        "row_id","ID","AGE","GENDER","RACE","DRIVING_EXPERIENCE",
        "EDUCATION","INCOME","CREDIT_SCORE","VEHICLE_OWNERSHIP",
        "VEHICLE_YEAR","MARRIED","CHILDREN","POSTAL_CODE",
        "ANNUAL_MILEAGE","VEHICLE_TYPE","SPEEDING_VIOLATIONS",
        "DUIS","PAST_ACCIDENTS","OUTCOME",
        "basic_risk_score","mileage_outlier_flag","source"
    ]
    df_new[silver_cols].to_sql("silver", conn, if_exists="append", index=False)
    pd.read_sql("SELECT * FROM silver", conn).to_csv(
        "data/silver/silver_data.csv", index=False
    )
    total = conn.execute("SELECT COUNT(*) FROM silver").fetchone()[0]
    conn.commit()
    conn.close()
    log_run(source="silver", rows_added=len(df_new))
    print(f"  Silver updated � added {len(df_new)} rows, total {total} rows.")
    print(f"  Missing values  : {df_new.isnull().sum().sum()}")
    print(f"  Claim rate      : {df_new['OUTCOME'].mean()*100:.1f}%")
    return len(df_new)

if __name__ == "__main__":
    print("=" * 45)
    print("SILVER � bronze to silver table")
    print("=" * 45)
    build_silver()
