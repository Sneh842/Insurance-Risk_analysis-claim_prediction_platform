import os
import sqlite3

print("Starting full reset...")

# Delete the database
if os.path.exists("data/insurance.db"):
    os.remove("data/insurance.db")
    print("  Deleted: data/insurance.db")
else:
    print("  No DB found, skipping")

# Delete all layer CSV backups
csv_files = [
    "data/bronze/bronze_data.csv",
    "data/silver/silver_data.csv",
    "data/gold/gold_data.csv",
]
for f in csv_files:
    if os.path.exists(f):
        os.remove(f)
        print(f"  Deleted: {f}")
    else:
        print(f"  Not found, skipping: {f}")

print("\nReset complete! Ready for fresh run.")