# fmt: off
from dotenv import load_dotenv
load_dotenv()
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# fmt: on

import sqlite3
import pandas as pd
from groq import Groq

DB_PATH = 'data/insurance.db'

# ── INITIALIZE GROQ CLIENT ────────────────────────────
API_KEY = os.environ.get('GROQ_API_KEY', 'your-groq-api-key-here')
client  = Groq(api_key=API_KEY)
MODEL   = 'llama-3.3-70b-versatile'   # free, fast, capable


# ── DATA CONTEXT BUILDER ──────────────────────────────
def get_data_context():
    """
    Pulls live statistics from DB and builds a text
    summary that the AI uses to answer questions.
    This is the RAG part of the chatbot.
    """
    conn = sqlite3.connect(DB_PATH)

    # Overall stats
    total      = conn.execute('SELECT COUNT(*) FROM gold').fetchone()[0]
    claims     = conn.execute('SELECT COUNT(*) FROM gold WHERE OUTCOME=1').fetchone()[0]
    high_risk  = conn.execute('SELECT COUNT(*) FROM gold WHERE is_high_risk=1').fetchone()[0]
    violations = conn.execute('SELECT COUNT(*) FROM gold WHERE has_violations=1').fetchone()[0]

    # Claim rate by age
    age_stats = pd.read_sql('''
        SELECT AGE,
               COUNT(*) as total,
               SUM(OUTCOME) as claims,
               ROUND(100.0*SUM(OUTCOME)/COUNT(*),1) as claim_rate
        FROM silver GROUP BY AGE
        ORDER BY claim_rate DESC
    ''', conn)

    # Claim rate by income
    income_stats = pd.read_sql('''
        SELECT INCOME,
               COUNT(*) as total,
               SUM(OUTCOME) as claims,
               ROUND(100.0*SUM(OUTCOME)/COUNT(*),1) as claim_rate
        FROM silver GROUP BY INCOME
        ORDER BY claim_rate DESC
    ''', conn)

    # Claim rate by vehicle type
    vehicle_stats = pd.read_sql('''
        SELECT VEHICLE_TYPE,
               COUNT(*) as total,
               SUM(OUTCOME) as claims,
               ROUND(100.0*SUM(OUTCOME)/COUNT(*),1) as claim_rate
        FROM silver GROUP BY VEHICLE_TYPE
        ORDER BY claim_rate DESC
    ''', conn)

    # Claim rate by gender
    gender_stats = pd.read_sql('''
        SELECT GENDER,
               COUNT(*) as total,
               SUM(OUTCOME) as claims,
               ROUND(100.0*SUM(OUTCOME)/COUNT(*),1) as claim_rate
        FROM silver GROUP BY GENDER
        ORDER BY claim_rate DESC
    ''', conn)

    # Claim rate by driving experience
    exp_stats = pd.read_sql('''
        SELECT DRIVING_EXPERIENCE,
               COUNT(*) as total,
               SUM(OUTCOME) as claims,
               ROUND(100.0*SUM(OUTCOME)/COUNT(*),1) as claim_rate
        FROM silver GROUP BY DRIVING_EXPERIENCE
        ORDER BY claim_rate DESC
    ''', conn)

    # High risk vs low risk
    risk_stats = pd.read_sql('''
        SELECT is_high_risk,
               COUNT(*) as total,
               SUM(OUTCOME) as claims,
               ROUND(100.0*SUM(OUTCOME)/COUNT(*),1) as claim_rate
        FROM gold GROUP BY is_high_risk
    ''', conn)

    # Motor data context
    try:
        motor_total  = conn.execute(
            'SELECT COUNT(*) FROM motor_policies'
        ).fetchone()[0]
        motor_claims = conn.execute(
            'SELECT COUNT(*) FROM motor_policies WHERE HAS_CLAIM=1'
        ).fetchone()[0]
        top_makes = pd.read_sql('''
            SELECT MAKE, COUNT(*) as count,
                   ROUND(AVG(PREMIUM),2) as avg_premium
            FROM motor_policies
            GROUP BY MAKE ORDER BY count DESC LIMIT 5
        ''', conn)
        motor_context = f"""
MOTOR VEHICLE DATA (2014-2018):
- Total policies : {motor_total:,}
- With claims    : {motor_claims:,}
- Claim rate     : {round(motor_claims/motor_total*100,1)}%
- Top makes      :
{top_makes.to_string(index=False)}
"""
    except Exception:
        motor_context = "Motor vehicle data not available."

    conn.close()

    context = f"""
You are an expert AI analyst for a Vehicle Insurance Risk Analytics Platform.
Answer ONLY using the live data provided below.
Be concise, professional, and always cite specific numbers.

=== LIVE DATABASE STATISTICS ===

OVERALL:
- Total policies    : {total:,}
- Total claims      : {claims:,}
- Overall claim rate: {round(claims/total*100,1)}%
- High risk drivers : {high_risk:,} ({round(high_risk/total*100,1)}%)
- Has violations    : {violations:,} ({round(violations/total*100,1)}%)

CLAIM RATE BY AGE:
{age_stats.to_string(index=False)}

CLAIM RATE BY INCOME:
{income_stats.to_string(index=False)}

CLAIM RATE BY VEHICLE TYPE:
{vehicle_stats.to_string(index=False)}

CLAIM RATE BY GENDER:
{gender_stats.to_string(index=False)}

CLAIM RATE BY DRIVING EXPERIENCE:
{exp_stats.to_string(index=False)}

HIGH RISK VS LOW RISK:
{risk_stats.to_string(index=False)}

{motor_context}

=== YOUR RULES ===
1. Always use specific numbers from the data above
2. If something is not in the data say so honestly
3. Keep answers under 5 sentences
4. You are helping insurance professionals make decisions
5. Always end with one actionable recommendation
"""
    return context


# ── CHAT HISTORY ──────────────────────────────────────
chat_history = []


def ask_bot(user_question, reset=False):
    """
    Main function called by Streamlit chatbot page.
    Sends question + live DB context to Groq/Llama3.
    Returns answer as string.
    """
    global chat_history

    if reset:
        chat_history = []
        return "Conversation cleared! Ask me anything about your insurance data."

    # Get fresh context every question
    context = get_data_context()

    # Build messages list for Groq
    # System message contains all the DB context
    messages = [
        {
            "role"   : "system",
            "content": context
        }
    ]

    # Add recent chat history (last 6 messages = 3 exchanges)
    if chat_history:
        messages.extend(chat_history[-6:])

    # Add current question
    messages.append({
        "role"   : "user",
        "content": user_question
    })

    try:
        response = client.chat.completions.create(
            model      = MODEL,
            messages   = messages,
            max_tokens = 1024,
            temperature= 0.3,   # lower = more focused answers
        )

        answer = response.choices[0].message.content

        # Save to history
        chat_history.append({
            "role"   : "user",
            "content": user_question
        })
        chat_history.append({
            "role"   : "assistant",
            "content": answer
        })

        return answer

    except Exception as e:
        error = f"Groq error: {str(e)}"
        print(error)
        return error


def get_auto_insights():
    """
    Auto generates 4 key insights shown on dashboard load.
    No user input needed — AI analyses data automatically.
    """
    context  = get_data_context()
    messages = [
        {"role": "system", "content": context},
        {"role": "user",   "content": """
Analyze this insurance data and give exactly 4 key business insights.
Format strictly as:
INSIGHT 1: [Short Title] - [One sentence with specific numbers]
INSIGHT 2: [Short Title] - [One sentence with specific numbers]
INSIGHT 3: [Short Title] - [One sentence with specific numbers]
INSIGHT 4: [Short Title] - [One sentence with specific numbers]

Focus on the most actionable findings for an insurance company.
"""}
    ]

    try:
        response = client.chat.completions.create(
            model      = MODEL,
            messages   = messages,
            max_tokens = 512,
            temperature= 0.3,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Could not generate insights: {e}"


def get_policy_explanation(row_dict, prediction_result):
    """
    Called after ML prediction in Streamlit.
    AI explains WHY a driver got their risk rating
    in plain English that anyone can understand.
    """
    context  = get_data_context()
    messages = [
        {"role": "system", "content": context},
        {"role": "user",   "content": f"""
A new insurance policy was just submitted:
- Age                : {row_dict.get('AGE')}
- Gender             : {row_dict.get('GENDER')}
- Income             : {row_dict.get('INCOME')}
- Driving experience : {row_dict.get('DRIVING_EXPERIENCE')}
- Vehicle type       : {row_dict.get('VEHICLE_TYPE')}
- Vehicle year       : {row_dict.get('VEHICLE_YEAR')}
- Credit score       : {row_dict.get('CREDIT_SCORE')}
- Annual mileage     : {row_dict.get('ANNUAL_MILEAGE')}
- Speeding violations: {row_dict.get('SPEEDING_VIOLATIONS')}
- DUIs               : {row_dict.get('DUIS')}
- Past accidents     : {row_dict.get('PAST_ACCIDENTS')}

ML model predicted:
- Claim probability  : {prediction_result.get('claim_percent')}
- Risk level         : {prediction_result.get('risk_level')}
- Risk score         : {prediction_result.get('risk_score')}

In 3-4 sentences explain WHY this driver received this
risk rating compared to the average driver in our database.
End with a clear premium recommendation.
"""}
    ]

    try:
        response = client.chat.completions.create(
            model      = MODEL,
            messages   = messages,
            max_tokens = 512,
            temperature= 0.3,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Could not generate explanation: {e}"


if __name__ == '__main__':
    print("=" * 50)
    print("CHATBOT TEST — Groq + Llama3")
    print("=" * 50)

    questions = [
        "What is the overall claim rate?",
        "Which age group is most risky?",
        "How does income affect claims?",
        "What are the top 3 risk factors?",
    ]

    for q in questions:
        print(f"\nQ: {q}")
        answer = ask_bot(q)
        print(f"A: {answer}")
        print("-" * 40)

    print("\nAUTO INSIGHTS:")
    print(get_auto_insights())

    print("\n" + "=" * 50)
    print("Chatbot working correctly!")
    print("=" * 50)