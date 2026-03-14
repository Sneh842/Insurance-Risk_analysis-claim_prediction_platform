import sqlite3
import os

DB_PATH = 'data/insurance.db'


def get_conn():
    """Get a database connection."""
    return sqlite3.connect(DB_PATH)


def setup_database():
    """
    Creates all tables in the database.
    Safe to call multiple times — uses CREATE IF NOT EXISTS.
    """
    conn = get_conn()
    cur = conn.cursor()

    # --- RAW POLICIES — exact copy of CSV, nothing changed ---
    cur.execute('''
        CREATE TABLE IF NOT EXISTS raw_policies (
            row_id             INTEGER PRIMARY KEY AUTOINCREMENT,
            ID                 INTEGER,
            AGE                TEXT,
            GENDER             TEXT,
            RACE               TEXT,
            DRIVING_EXPERIENCE TEXT,
            EDUCATION          TEXT,
            INCOME             TEXT,
            CREDIT_SCORE       REAL,
            VEHICLE_OWNERSHIP  INTEGER,
            VEHICLE_YEAR       TEXT,
            MARRIED            INTEGER,
            CHILDREN           INTEGER,
            POSTAL_CODE        INTEGER,
            ANNUAL_MILEAGE     REAL,
            VEHICLE_TYPE       TEXT,
            SPEEDING_VIOLATIONS INTEGER,
            DUIS               INTEGER,
            PAST_ACCIDENTS     INTEGER,
            OUTCOME            INTEGER,
            ingested_at        TEXT,
            source             TEXT
        )
    ''')

    # --- BRONZE — raw copy with timestamp ---
    cur.execute('''
        CREATE TABLE IF NOT EXISTS bronze (
            row_id             INTEGER PRIMARY KEY,
            ID                 INTEGER,
            AGE                TEXT,
            GENDER             TEXT,
            RACE               TEXT,
            DRIVING_EXPERIENCE TEXT,
            EDUCATION          TEXT,
            INCOME             TEXT,
            CREDIT_SCORE       REAL,
            VEHICLE_OWNERSHIP  INTEGER,
            VEHICLE_YEAR       TEXT,
            MARRIED            INTEGER,
            CHILDREN           INTEGER,
            POSTAL_CODE        INTEGER,
            ANNUAL_MILEAGE     REAL,
            VEHICLE_TYPE       TEXT,
            SPEEDING_VIOLATIONS INTEGER,
            DUIS               INTEGER,
            PAST_ACCIDENTS     INTEGER,
            OUTCOME            INTEGER,
            ingested_at        TEXT,
            source             TEXT
        )
    ''')

    # --- SILVER — cleaned data ---
    cur.execute('''
        CREATE TABLE IF NOT EXISTS silver (
            row_id                INTEGER PRIMARY KEY,
            ID                    INTEGER,
            AGE                   TEXT,
            GENDER                TEXT,
            RACE                  TEXT,
            DRIVING_EXPERIENCE    TEXT,
            EDUCATION             TEXT,
            INCOME                TEXT,
            CREDIT_SCORE          REAL,
            VEHICLE_OWNERSHIP     INTEGER,
            VEHICLE_YEAR          TEXT,
            MARRIED               INTEGER,
            CHILDREN              INTEGER,
            POSTAL_CODE           INTEGER,
            ANNUAL_MILEAGE        REAL,
            VEHICLE_TYPE          TEXT,
            SPEEDING_VIOLATIONS   INTEGER,
            DUIS                  INTEGER,
            PAST_ACCIDENTS        INTEGER,
            OUTCOME               INTEGER,
            basic_risk_score      INTEGER,
            mileage_outlier_flag  INTEGER,
            source                TEXT
        )
    ''')

    # --- GOLD — fully encoded, ML ready ---
    cur.execute('''
        CREATE TABLE IF NOT EXISTS gold (
            row_id               INTEGER PRIMARY KEY,
            ID                   INTEGER,
            OUTCOME              INTEGER,
            age_encoded          INTEGER,
            experience_encoded   INTEGER,
            education_encoded    INTEGER,
            income_encoded       INTEGER,
            gender_male          INTEGER,
            vehicle_type_suv     INTEGER,
            vehicle_year_before  INTEGER,
            credit_score_norm    REAL,
            mileage_norm         REAL,
            basic_risk_score     INTEGER,
            is_high_risk         INTEGER,
            has_violations       INTEGER,
            SPEEDING_VIOLATIONS  INTEGER,
            DUIS                 INTEGER,
            PAST_ACCIDENTS       INTEGER,
            ANNUAL_MILEAGE       REAL,
            CREDIT_SCORE         REAL,
            MARRIED              INTEGER,
            CHILDREN             INTEGER,
            source               TEXT
        )
    ''')

    # --- WATERMARK — tracks last processed row ---
    cur.execute('''
        CREATE TABLE IF NOT EXISTS watermark (
            id           INTEGER PRIMARY KEY,
            last_row     INTEGER DEFAULT 0,
            last_run     TEXT
        )
    ''')
    cur.execute(
        'INSERT OR IGNORE INTO watermark (id, last_row) VALUES (1, 0)'
    )

    # --- PIPELINE LOG — records every run ---
    cur.execute('''
        CREATE TABLE IF NOT EXISTS pipeline_log (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            run_time   TEXT,
            source     TEXT,
            rows_added INTEGER,
            status     TEXT
        )
    ''')

    conn.commit()
    conn.close()
    print("  Database ready — all tables created.")


def log_run(source, rows_added, status='success'):
    """Log every pipeline run into pipeline_log table."""
    from datetime import datetime
    conn = get_conn()
    conn.execute(
        'INSERT INTO pipeline_log (run_time, source, rows_added, status) VALUES (?,?,?,?)',
        (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), source, rows_added, status)
    )
    conn.commit()
    conn.close()


def get_watermark():
    """Return the last processed row number."""
    conn = get_conn()
    val = conn.execute(
        'SELECT last_row FROM watermark WHERE id=1').fetchone()[0]
    conn.close()
    return val


def set_watermark(row_count):
    """Update watermark after processing."""
    from datetime import datetime
    conn = get_conn()
    conn.execute(
        'UPDATE watermark SET last_row=?, last_run=? WHERE id=1',
        (row_count, datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    )
    conn.commit()
    conn.close()


if __name__ == '__main__':
    print("Setting up database...")
    setup_database()
    print(f"Database created at: {os.path.abspath(DB_PATH)}")
