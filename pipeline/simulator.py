# fmt: off
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# fmt: on

import random
import time
import pandas as pd
from faker import Faker
from pipeline.database import get_conn
from run_pipeline import run_single_row_pipeline, get_stats

fake = Faker()

# ── VALID VALUES (must match your dataset exactly) ────
AGES         = ['16-25', '26-39', '40-64', '65+']
GENDERS      = ['male', 'female']
RACES        = ['majority', 'minority']
EXPERIENCES  = ['0-9y', '10-19y', '20-29y', '30y+']
EDUCATIONS   = ['none', 'high school', 'university']
INCOMES      = ['poverty', 'working class', 'middle class', 'upper class']
VEHICLE_TYPE = ['sedan', 'suv']
VEHICLE_YEAR = ['before 2015', 'after 2015']
POSTAL_CODES = [10238, 32765, 21217, 44901]


def generate_random_policy():
    """
    Generates one realistic fake insurance policy row.
    Uses weighted probabilities to make data realistic.
    """
    # Pick age — younger drivers more common
    age = random.choices(
        AGES, weights=[30, 35, 25, 10]
    )[0]

    # Pick experience — correlates with age realistically
    if age == '16-25':
        exp = random.choices(EXPERIENCES, weights=[90, 8, 1, 1])[0]
    elif age == '26-39':
        exp = random.choices(EXPERIENCES, weights=[40, 45, 10, 5])[0]
    elif age == '40-64':
        exp = random.choices(EXPERIENCES, weights=[10, 30, 40, 20])[0]
    else:
        exp = random.choices(EXPERIENCES, weights=[5, 10, 30, 55])[0]

    # Speeding violations — younger drivers more likely
    if age == '16-25':
        speeding = random.choices([0,1,2,3,4,5], weights=[50,25,12,8,3,2])[0]
    else:
        speeding = random.choices([0,1,2,3,4,5], weights=[70,15,8,4,2,1])[0]

    # DUIs — rare but possible
    dui = random.choices([0,1,2,3], weights=[88,8,3,1])[0]

    # Past accidents
    accidents = random.choices([0,1,2,3,4], weights=[60,22,10,5,3])[0]

    # Credit score — normal distribution between 0.2 and 0.95
    credit = round(min(0.95, max(0.2, random.gauss(0.55, 0.15))), 6)

    # Annual mileage — normal distribution
    mileage = round(min(30000, max(1000, random.gauss(12000, 3500))), 1)

    # Income
    income = random.choices(
        INCOMES, weights=[15, 35, 35, 15]
    )[0]

    # Education
    education = random.choices(
        EDUCATIONS, weights=[10, 50, 40]
    )[0]

    # Outcome — high risk drivers more likely to claim
    risk_score = speeding * 2 + dui * 4 + accidents * 3
    if risk_score >= 6:
        outcome = random.choices([0, 1], weights=[40, 60])[0]
    elif risk_score >= 3:
        outcome = random.choices([0, 1], weights=[60, 40])[0]
    else:
        outcome = random.choices([0, 1], weights=[78, 22])[0]

    return {
        'AGE'                : age,
        'GENDER'             : random.choice(GENDERS),
        'RACE'               : random.choices(RACES, weights=[75, 25])[0],
        'DRIVING_EXPERIENCE' : exp,
        'EDUCATION'          : education,
        'INCOME'             : income,
        'CREDIT_SCORE'       : credit,
        'VEHICLE_OWNERSHIP'  : random.choices([0, 1], weights=[20, 80])[0],
        'VEHICLE_YEAR'       : random.choice(VEHICLE_YEAR),
        'MARRIED'            : random.choices([0, 1], weights=[45, 55])[0],
        'CHILDREN'           : random.choices([0, 1], weights=[50, 50])[0],
        'POSTAL_CODE'        : random.choice(POSTAL_CODES),
        'ANNUAL_MILEAGE'     : mileage,
        'VEHICLE_TYPE'       : random.choice(VEHICLE_TYPE),
        'SPEEDING_VIOLATIONS': speeding,
        'DUIS'               : dui,
        'PAST_ACCIDENTS'     : accidents,
        'OUTCOME'            : outcome,
    }


def simulate_once():
    """
    Generates exactly ONE new policy and runs it
    through the full pipeline.
    Returns the generated row and its stats.
    """
    row = generate_random_policy()

    print("\n--- New simulated policy ---")
    print(f"  Age        : {row['AGE']}")
    print(f"  Gender     : {row['GENDER']}")
    print(f"  Income     : {row['INCOME']}")
    print(f"  Vehicle    : {row['VEHICLE_TYPE']} ({row['VEHICLE_YEAR']})")
    print(f"  Violations : {row['SPEEDING_VIOLATIONS']} speeding, {row['DUIS']} DUI")
    print(f"  Accidents  : {row['PAST_ACCIDENTS']}")
    print(f"  Outcome    : {'CLAIM' if row['OUTCOME'] == 1 else 'NO CLAIM'}")

    row_id = run_single_row_pipeline(row)
    print(f"  Saved as row_id: {row_id}")
    return row, row_id


def simulate_continuous(interval_seconds=30, max_rows=None):
    """
    Runs forever — generates a new policy every N seconds.
    Perfect for live demo — database keeps growing automatically.
    Press Ctrl+C to stop.

    interval_seconds : how often to generate a new row
    max_rows         : stop after this many rows (None = run forever)
    """
    print("=" * 50)
    print(f"SIMULATOR STARTED")
    print(f"Generating 1 new policy every {interval_seconds} seconds")
    print(f"Press Ctrl+C to stop")
    print("=" * 50)

    count = 0
    while True:
        try:
            simulate_once()
            count += 1

            stats = get_stats()
            print(f"\n  DB totals after {count} simulated rows:")
            print(f"  Total policies : {stats['total']:,}")
            print(f"  Claim rate     : {stats['claim_rate']}%")
            print(f"  High risk      : {stats['high_risk']:,}")

            if max_rows and count >= max_rows:
                print(f"\nReached max {max_rows} rows. Stopping.")
                break

            print(f"\n  Waiting {interval_seconds}s for next row...")
            time.sleep(interval_seconds)

        except KeyboardInterrupt:
            print(f"\n\nSimulator stopped. Generated {count} rows total.")
            break


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Insurance data simulator')
    parser.add_argument(
        '--mode',
        choices=['once', 'continuous'],
        default='once',
        help='once = generate 1 row, continuous = keep generating'
    )
    parser.add_argument(
        '--interval',
        type=int,
        default=30,
        help='Seconds between rows in continuous mode (default 30)'
    )
    parser.add_argument(
        '--max',
        type=int,
        default=None,
        help='Max rows to generate in continuous mode'
    )
    args = parser.parse_args()

    if args.mode == 'once':
        simulate_once()
        print("\nFinal DB stats:")
        stats = get_stats()
        for k, v in stats.items():
            print(f"  {k:15s}: {v}")

    elif args.mode == 'continuous':
        simulate_continuous(
            interval_seconds=args.interval,
            max_rows=args.max
        )