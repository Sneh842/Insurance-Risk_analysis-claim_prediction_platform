with open('requirements.txt', 'r') as f:
    content = f.read().lower()

print("Checking required packages...")
print("=" * 45)

required = [
    'streamlit',
    'pandas',
    'numpy',
    'scikit-learn',
    'plotly',
    'groq',
    'faker',
    'joblib',
    'python-dotenv',
    'schedule',
    'google-genai',
    'anthropic',
    'openpyxl',
]

all_good = True
for pkg in required:
    found  = pkg.lower() in content
    icon   = "✓" if found else "✗"
    status = "OK" if found else "MISSING"
    print(f"  {icon} {pkg:25s} {status}")
    if not found:
        all_good = False

print("=" * 45)
if all_good:
    print("All packages present — ready for Docker!")
else:
    print("Run: pip install <missing package>")
    print("Then: pip freeze > requirements.txt")