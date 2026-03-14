import pandas as pd
from datetime import datetime
from pipeline.database import get_conn, get_watermark, set_watermark, log_run, setup_database

CSV_PATH = 'data/raw/Car_Insurance_Claim.csv'


def clean_incoming(df, source='csv'):
    """
    Standardize any incoming dataframe —
    works for both CSV rows AND manual form rows.
    """
    # Uppercase all column names
    df.columns = [c.strip().upper() for c in df.columns]

    # Fill missing values safely
    df['OUTCOME'] = pd.to_numeric(
        df.get('OUTCOME',            0),     errors='coerce').fillna(0).astype(int)
    df['CREDIT_SCORE'] = pd.to_numeric(
        df.get('CREDIT_SCORE',       0.5),   errors='coerce').fillna(0.5)
    df['ANNUAL_MILEAGE'] = pd.to_numeric(
        df.get('ANNUAL_MILEAGE',     12000), errors='coerce').fillna(12000)
    df['VEHICLE_OWNERSHIP'] = pd.to_numeric(
        df.get('VEHICLE_OWNERSHIP',  1),     errors='coerce').fillna(1).astype(int)
    df['MARRIED'] = pd.to_numeric(
        df.get('MARRIED',            0),     errors='coerce').fillna(0).astype(int)
    df['CHILDREN'] = pd.to_numeric(
        df.get('CHILDREN',           0),     errors='coerce').fillna(0).astype(int)
    df['SPEEDING_VIOLATIONS'] = pd.to_numeric(
        df.get('SPEEDING_VIOLATIONS', 0),     errors='coerce').fillna(0).astype(int)
    df['DUIS'] = pd.to_numeric(
        df.get('DUIS',               0),     errors='coerce').fillna(0).astype(int)
    df['PAST_ACCIDENTS'] = pd.to_numeric(
        df.get('PAST_ACCIDENTS',     0),     errors='coerce').fillna(0).astype(int)
    df['POSTAL_CODE'] = pd.to_numeric(
        df.get('POSTAL_CODE',        10000), errors='coerce').fillna(10000).astype(int)

    # Standardize all text to lowercase
    text_cols = ['AGE', 'GENDER', 'RACE', 'DRIVING_EXPERIENCE',
                 'EDUCATION', 'INCOME', 'VEHICLE_TYPE', 'VEHICLE_YEAR']
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()

    # Add ID if missing
    if 'ID' not in df.columns or df['ID'].isnull().all():
        conn = get_conn()
        last_id = pd.read_sql(
            'SELECT MAX(ID) as m FROM raw_policies', conn
        )['m'][0]
        conn.close()
        last_id = int(last_id) if last_id else 100000
        df['ID'] = range(last_id + 1, last_id + 1 + len(df))

    # Add metadata
    df['ingested_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    df['source'] = source

    return df


def ingest_csv():
    """
    Load ONLY new rows from CSV into raw_policies.
    Uses watermark to skip already-processed rows.
    """
    setup_database()

    df_full = pd.read_csv(CSV_PATH)
    total_rows = len(df_full)
    last_row = get_watermark()

    print(f"  CSV total rows    : {total_rows}")
    print(f"  Already processed : {last_row}")
    print(f"  New rows          : {total_rows - last_row}")

    if total_rows <= last_row:
        print("  Nothing new — skipping.")
        return 0

    # Slice only new rows
    df_new = df_full.iloc[last_row:total_rows].copy()
    df_new = clean_incoming(df_new, source='initial_csv')

    # Insert into raw_policies
    conn = get_conn()
    df_new.to_sql('raw_policies', conn, if_exists='append', index=False)
    conn.close()

    # Update watermark
    set_watermark(total_rows)
    log_run(source='initial_csv', rows_added=len(df_new))

    print(f"  Inserted {len(df_new)} rows into raw_policies.")
    return len(df_new)


def ingest_single_row(row_dict):
    """
    Called when user submits the Streamlit form.
    row_dict = one policy as a Python dictionary.
    Returns the row_id assigned in DB.
    """
    setup_database()

    df = pd.DataFrame([row_dict])
    df = clean_incoming(df, source='manual_form')

    conn = get_conn()
    df.to_sql('raw_policies', conn, if_exists='append', index=False)

    # Get the row_id that was just inserted
    row_id = conn.execute(
        'SELECT MAX(row_id) FROM raw_policies'
    ).fetchone()[0]
    conn.close()

    log_run(source='manual_form', rows_added=1)
    print(f"  Single row inserted — row_id: {row_id}")
    return row_id


def ingest_uploaded_csv(df_upload):
    """
    Called when user uploads a CSV through Streamlit.
    df_upload = dataframe from st.file_uploader.
    """
    setup_database()

    df = df_upload.copy()
    df = clean_incoming(df, source='csv_upload')

    conn = get_conn()
    df.to_sql('raw_policies', conn, if_exists='append', index=False)

    # Get row_ids just inserted
    total = conn.execute(
        'SELECT COUNT(*) FROM raw_policies'
    ).fetchone()[0]
    conn.close()

    log_run(source='csv_upload', rows_added=len(df))
    print(f"  Uploaded {len(df)} rows into raw_policies.")
    return len(df)


if __name__ == '__main__':
    print("=" * 45)
    print("INGEST — CSV → raw_policies")
    print("=" * 45)
    rows = ingest_csv()
    print(f"\nDone. {rows} rows ingested.")

    # Quick verify
    conn = get_conn()
    total = pd.read_sql(
        'SELECT COUNT(*) as c FROM raw_policies', conn
    )['c'][0]
    conn.close()
    print(f"raw_policies table now has: {total} rows")
