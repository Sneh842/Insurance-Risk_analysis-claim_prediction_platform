import sqlite3

conn = sqlite3.connect('data/insurance.db')

print("Insurance pipeline tables:")
for t in ['raw_policies', 'bronze', 'silver', 'gold']:
    c = conn.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]
    print(f'  {t:20s}: {c:,} rows')

print("\nMotor data table:")
c = conn.execute('SELECT COUNT(*) FROM motor_policies').fetchone()[0]
print(f'  motor_policies      : {c:,} rows')

conn.close()