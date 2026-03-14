# fmt: off
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# fmt: on

import pandas as pd
import numpy as np
import joblib
import sqlite3

MODEL_PATH = 'models/claim_model.pkl'
COLS_PATH  = 'models/feature_columns.pkl'
DB_PATH    = 'data/insurance.db'

# ── LOAD MODEL ONCE WHEN FILE IS IMPORTED ─────────────
# This means the model loads only once, not on every prediction
try:
    model        = joblib.load(MODEL_PATH)
    feature_cols = joblib.load(COLS_PATH)
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    print(f"  Warning: Model not loaded — {e}")
    print("  Run ml/train.py first to train the model.")


def prepare_features(row_dict):
    """
    Takes a raw row dictionary (from Streamlit form)
    and converts it into the exact feature format
    the ML model expects.
    Returns a DataFrame with one row.
    """
    age_map = {
        '16-25': 1, '26-39': 2, '40-64': 3, '65+': 4
    }
    exp_map = {
        '0-9y': 1, '10-19y': 2, '20-29y': 3, '30y+': 4
    }
    edu_map = {
        'none': 0, 'high school': 1, 'university': 2
    }
    income_map = {
        'poverty': 1, 'working class': 2,
        'middle class': 3, 'upper class': 4
    }

    # Get raw values — lowercase to match training data
    age        = str(row_dict.get('AGE', '26-39')).lower()
    experience = str(row_dict.get('DRIVING_EXPERIENCE', '0-9y')).lower()
    education  = str(row_dict.get('EDUCATION', 'high school')).lower()
    income     = str(row_dict.get('INCOME', 'working class')).lower()
    gender     = str(row_dict.get('GENDER', 'male')).lower()
    veh_type   = str(row_dict.get('VEHICLE_TYPE', 'sedan')).lower()
    veh_year   = str(row_dict.get('VEHICLE_YEAR', 'after 2015')).lower()

    speeding   = int(row_dict.get('SPEEDING_VIOLATIONS', 0))
    duis       = int(row_dict.get('DUIS', 0))
    accidents  = int(row_dict.get('PAST_ACCIDENTS', 0))
    married    = int(row_dict.get('MARRIED', 0))
    children   = int(row_dict.get('CHILDREN', 0))
    credit     = float(row_dict.get('CREDIT_SCORE', 0.5))
    mileage    = float(row_dict.get('ANNUAL_MILEAGE', 12000))

    # Calculate derived features
    basic_risk_score = speeding * 2 + duis * 4 + accidents * 3
    is_high_risk     = 1 if basic_risk_score >= 3 else 0
    has_violations   = 1 if (speeding > 0 or duis > 0) else 0

    # Normalize credit score and mileage using DB stats
    try:
        conn   = sqlite3.connect(DB_PATH)
        cs_min = conn.execute('SELECT MIN(CREDIT_SCORE) FROM silver').fetchone()[0]
        cs_max = conn.execute('SELECT MAX(CREDIT_SCORE) FROM silver').fetchone()[0]
        am_min = conn.execute('SELECT MIN(ANNUAL_MILEAGE) FROM silver').fetchone()[0]
        am_max = conn.execute('SELECT MAX(ANNUAL_MILEAGE) FROM silver').fetchone()[0]
        conn.close()
    except Exception:
        cs_min, cs_max = 0.2, 0.95
        am_min, am_max = 1000, 30000

    credit_norm  = (credit  - cs_min) / (cs_max - cs_min)
    mileage_norm = (mileage - am_min) / (am_max - am_min)
    credit_norm  = max(0, min(1, credit_norm))
    mileage_norm = max(0, min(1, mileage_norm))

    # Build feature row in exact same order as training
    features = {
        'age_encoded'        : age_map.get(age, 2),
        'experience_encoded' : exp_map.get(experience, 1),
        'education_encoded'  : edu_map.get(education, 1),
        'income_encoded'     : income_map.get(income, 2),
        'gender_male'        : 1 if gender == 'male' else 0,
        'vehicle_type_suv'   : 1 if veh_type == 'suv' else 0,
        'vehicle_year_before': 1 if veh_year == 'before 2015' else 0,
        'credit_score_norm'  : credit_norm,
        'mileage_norm'       : mileage_norm,
        'basic_risk_score'   : basic_risk_score,
        'is_high_risk'       : is_high_risk,
        'has_violations'     : has_violations,
        'SPEEDING_VIOLATIONS': speeding,
        'DUIS'               : duis,
        'PAST_ACCIDENTS'     : accidents,
        'MARRIED'            : married,
        'CHILDREN'           : children,
    }

    return pd.DataFrame([features])[feature_cols]


def predict_claim(row_dict):
    """
    Main function called by Streamlit form.

    Takes a dict of policy details,
    returns a full prediction result dict with:
    - will_claim       : 0 or 1
    - claim_probability: 0.0 to 1.0
    - risk_level       : Low / Medium / High
    - risk_score       : raw number
    - confidence       : percentage string
    - explanation      : human readable explanation
    """
    if not MODEL_LOADED:
        return {
            'error'      : 'Model not trained yet. Run ml/train.py first.',
            'will_claim' : 0,
            'claim_probability': 0,
            'risk_level' : 'Unknown',
        }

    # Prepare features
    X = prepare_features(row_dict)

    # Get prediction and probability
    prediction   = model.predict(X)[0]
    probability  = model.predict_proba(X)[0][1]  # probability of claim=1

    # Calculate risk score
    speeding  = int(row_dict.get('SPEEDING_VIOLATIONS', 0))
    duis      = int(row_dict.get('DUIS', 0))
    accidents = int(row_dict.get('PAST_ACCIDENTS', 0))
    risk_score = speeding * 2 + duis * 4 + accidents * 3

    # Determine risk level from probability
    if probability >= 0.65:
        risk_level = 'High'
        risk_color = 'red'
    elif probability >= 0.35:
        risk_level = 'Medium'
        risk_color = 'orange'
    else:
        risk_level = 'Low'
        risk_color = 'green'

    # Build human readable explanation
    reasons = []
    if duis > 0:
        reasons.append(f"{duis} DUI offence(s) — very high risk factor")
    if accidents > 0:
        reasons.append(f"{accidents} past accident(s) — direct claim history")
    if speeding > 0:
        reasons.append(f"{speeding} speeding violation(s) — risky behaviour")
    age = str(row_dict.get('AGE', '')).lower()
    if age == '16-25':
        reasons.append("Young driver (16-25) — statistically higher risk")
    credit = float(row_dict.get('CREDIT_SCORE', 0.5))
    if credit < 0.35:
        reasons.append(f"Low credit score ({credit:.2f}) — correlates with claims")
    if not reasons:
        reasons.append("Clean driving record and good profile")

    result = {
        'will_claim'        : int(prediction),
        'claim_probability' : round(float(probability), 4),
        'claim_percent'     : f"{probability*100:.1f}%",
        'risk_level'        : risk_level,
        'risk_color'        : risk_color,
        'risk_score'        : risk_score,
        'confidence'        : f"{max(probability, 1-probability)*100:.1f}%",
        'reasons'           : reasons,
        'recommendation'    : get_recommendation(risk_level, probability),
    }

    return result


def get_recommendation(risk_level, probability):
    """Returns an actionable recommendation based on risk."""
    if risk_level == 'High':
        return (
            "Recommend HIGH PREMIUM. Consider requiring defensive "
            "driving course. Flag for manual underwriter review."
        )
    elif risk_level == 'Medium':
        return (
            "Recommend STANDARD PREMIUM with caution clause. "
            "Monitor driving record annually."
        )
    else:
        return (
            "Recommend STANDARD or DISCOUNTED PREMIUM. "
            "Low risk profile — good candidate for loyalty rewards."
        )


def predict_batch_from_db():
    """
    Scores ALL rows in gold table that don't have
    a prediction yet. Saves results back to DB.
    Useful for bulk scoring.
    """
    if not MODEL_LOADED:
        print("Model not loaded. Run ml/train.py first.")
        return

    conn    = get_conn() if False else sqlite3.connect(DB_PATH)
    df_gold = pd.read_sql('SELECT * FROM gold', conn)

    print(f"Scoring {len(df_gold):,} rows from gold table...")

    # Rebuild original dict format from gold columns
    predictions = []
    for _, row in df_gold.iterrows():
        row_dict = {
            'AGE'                : ['16-25','26-39','40-64','65+'][int(row['age_encoded'])-1] if row['age_encoded'] else '26-39',
            'DRIVING_EXPERIENCE' : ['0-9y','10-19y','20-29y','30y+'][int(row['experience_encoded'])-1] if row['experience_encoded'] else '0-9y',
            'EDUCATION'          : ['none','high school','university'][int(row['education_encoded'])] if row['education_encoded'] is not None else 'high school',
            'INCOME'             : ['poverty','working class','middle class','upper class'][int(row['income_encoded'])-1] if row['income_encoded'] else 'working class',
            'GENDER'             : 'male' if row['gender_male'] == 1 else 'female',
            'VEHICLE_TYPE'       : 'suv' if row['vehicle_type_suv'] == 1 else 'sedan',
            'VEHICLE_YEAR'       : 'before 2015' if row['vehicle_year_before'] == 1 else 'after 2015',
            'CREDIT_SCORE'       : row['CREDIT_SCORE'],
            'ANNUAL_MILEAGE'     : row['ANNUAL_MILEAGE'],
            'SPEEDING_VIOLATIONS': row['SPEEDING_VIOLATIONS'],
            'DUIS'               : row['DUIS'],
            'PAST_ACCIDENTS'     : row['PAST_ACCIDENTS'],
            'MARRIED'            : row['MARRIED'],
            'CHILDREN'           : row['CHILDREN'],
        }
        result = predict_claim(row_dict)
        predictions.append(result['claim_probability'])

    df_gold['predicted_claim_prob'] = predictions
    df_gold['predicted_risk_level'] = [
        'High' if p >= 0.65 else 'Medium' if p >= 0.35 else 'Low'
        for p in predictions
    ]

    # Save predictions back to DB
    conn.execute('DROP TABLE IF EXISTS gold_predictions')
    df_gold.to_sql('gold_predictions', conn, index=False)
    conn.commit()
    conn.close()

    print(f"Predictions saved to gold_predictions table.")
    print(f"High risk   : {sum(1 for p in predictions if p >= 0.65):,}")
    print(f"Medium risk : {sum(1 for p in predictions if 0.35 <= p < 0.65):,}")
    print(f"Low risk    : {sum(1 for p in predictions if p < 0.35):,}")


if __name__ == '__main__':
    print("=" * 50)
    print("ML PREDICT — testing with sample policies")
    print("=" * 50)

    # Test 1 — High risk driver
    print("\nTest 1 — High risk driver:")
    test1 = {
        'AGE'                : '16-25',
        'GENDER'             : 'male',
        'DRIVING_EXPERIENCE' : '0-9y',
        'EDUCATION'          : 'none',
        'INCOME'             : 'poverty',
        'CREDIT_SCORE'       : 0.25,
        'ANNUAL_MILEAGE'     : 18000,
        'VEHICLE_TYPE'       : 'suv',
        'VEHICLE_YEAR'       : 'before 2015',
        'SPEEDING_VIOLATIONS': 3,
        'DUIS'               : 1,
        'PAST_ACCIDENTS'     : 2,
        'MARRIED'            : 0,
        'CHILDREN'           : 0,
    }
    result1 = predict_claim(test1)
    print(f"  Claim probability : {result1['claim_percent']}")
    print(f"  Risk level        : {result1['risk_level']}")
    print(f"  Risk score        : {result1['risk_score']}")
    print(f"  Reasons           :")
    for r in result1['reasons']:
        print(f"    - {r}")
    print(f"  Recommendation    : {result1['recommendation']}")

    # Test 2 — Low risk driver
    print("\nTest 2 — Low risk driver:")
    test2 = {
        'AGE'                : '40-64',
        'GENDER'             : 'female',
        'DRIVING_EXPERIENCE' : '20-29y',
        'EDUCATION'          : 'university',
        'INCOME'             : 'upper class',
        'CREDIT_SCORE'       : 0.85,
        'ANNUAL_MILEAGE'     : 8000,
        'VEHICLE_TYPE'       : 'sedan',
        'VEHICLE_YEAR'       : 'after 2015',
        'SPEEDING_VIOLATIONS': 0,
        'DUIS'               : 0,
        'PAST_ACCIDENTS'     : 0,
        'MARRIED'            : 1,
        'CHILDREN'           : 1,
    }
    result2 = predict_claim(test2)
    print(f"  Claim probability : {result2['claim_percent']}")
    print(f"  Risk level        : {result2['risk_level']}")
    print(f"  Risk score        : {result2['risk_score']}")
    print(f"  Recommendation    : {result2['recommendation']}")

    print("\n" + "=" * 50)
    print("predict.py working correctly!")
    print("=" * 50)