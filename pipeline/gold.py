import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.database import get_conn, log_run
import pandas as pd


def build_gold():
    conn = get_conn()
    df_silver = pd.read_sql("SELECT * FROM silver", conn)
    df_exists = pd.read_sql("SELECT row_id FROM gold",   conn)
    existing_ids = set(df_exists["row_id"].tolist())
    df_new = df_silver[~df_silver["row_id"].isin(existing_ids)].copy()

    if len(df_new) == 0:
        print("  Gold already up to date.")
        conn.close()
        return 0

    df_new["age_encoded"]        = df_new["AGE"].map({"16-25":1,"26-39":2,"40-64":3,"65+":4})
    df_new["experience_encoded"] = df_new["DRIVING_EXPERIENCE"].map({"0-9y":1,"10-19y":2,"20-29y":3,"30y+":4})
    df_new["education_encoded"]  = df_new["EDUCATION"].map({"none":0,"high school":1,"university":2})
    df_new["income_encoded"]     = df_new["INCOME"].map({"poverty":1,"working class":2,"middle class":3,"upper class":4})
    df_new["gender_male"]        = (df_new["GENDER"]       == "male").astype(int)
    df_new["vehicle_type_suv"]   = (df_new["VEHICLE_TYPE"] == "suv").astype(int)
    df_new["vehicle_year_before"]= (df_new["VEHICLE_YEAR"] == "before 2015").astype(int)

    cs_min = df_silver["CREDIT_SCORE"].min()
    cs_max = df_silver["CREDIT_SCORE"].max()
    am_min = df_silver["ANNUAL_MILEAGE"].min()
    am_max = df_silver["ANNUAL_MILEAGE"].max()

    df_new["credit_score_norm"] = ((df_new["CREDIT_SCORE"]   - cs_min) / (cs_max - cs_min)).clip(0,1)
    df_new["mileage_norm"]      = ((df_new["ANNUAL_MILEAGE"] - am_min) / (am_max - am_min)).clip(0,1)
    df_new["is_high_risk"]      = (df_new["basic_risk_score"] >= 3).astype(int)
    df_new["has_violations"]    = ((df_new["SPEEDING_VIOLATIONS"] > 0) | (df_new["DUIS"] > 0)).astype(int)

    gold_cols = [
        "row_id","ID","OUTCOME",
        "age_encoded","experience_encoded","education_encoded","income_encoded",
        "gender_male","vehicle_type_suv","vehicle_year_before",
        "credit_score_norm","mileage_norm",
        "basic_risk_score","is_high_risk","has_violations",
        "SPEEDING_VIOLATIONS","DUIS","PAST_ACCIDENTS",
        "ANNUAL_MILEAGE","CREDIT_SCORE","MARRIED","CHILDREN","source"
    ]
    df_new[gold_cols].to_sql("gold", conn, if_exists="append", index=False)
    pd.read_sql("SELECT * FROM gold", conn).to_csv(
        "data/gold/gold_data.csv", index=False
    )
    total = conn.execute("SELECT COUNT(*) FROM gold").fetchone()[0]
    conn.commit()
    conn.close()
    log_run(source="gold", rows_added=len(df_new))
    print(f"  Gold updated � added {len(df_new)} rows, total {total} rows.")
    print(f"  High risk drivers : {df_new['is_high_risk'].sum()}")
    print(f"  Has violations    : {df_new['has_violations'].sum()}")
    return len(df_new)

if __name__ == "__main__":
    print("=" * 45)
    print("GOLD � silver to gold table")
    print("=" * 45)
    build_gold()
