# fmt: off
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# fmt: on

from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px
import plotly.graph_objects as go

from run_pipeline      import run_single_row_pipeline, get_stats
from ml.predict        import predict_claim
from chatbot.bot       import ask_bot, get_auto_insights, get_policy_explanation

# ── PAGE CONFIG ───────────────────────────────────────
st.set_page_config(
    page_title = "Insurance Risk Platform",
    page_icon  = "🚗",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

DB_PATH = 'data/insurance.db'

# ── CUSTOM CSS ────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin: 5px;
    }
    .risk-high   { background-color: #ff4444; color: white;
                   padding: 10px; border-radius: 8px; text-align: center; }
    .risk-medium { background-color: #ffaa00; color: white;
                   padding: 10px; border-radius: 8px; text-align: center; }
    .risk-low    { background-color: #00cc44; color: white;
                   padding: 10px; border-radius: 8px; text-align: center; }
    .insight-box { background-color: #f0f2f6;
                   padding: 15px; border-radius: 10px;
                   border-left: 4px solid #667eea; margin: 8px 0; }
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown("""
<style>
    div[role="radiogroup"] label {
        font-size: 34px !important;
        font-weight: 500 !important;
        padding: 8px 0px !important;
        line-height: 1.6 !important;
    }
    div[role="radiogroup"] label:hover {
        color: #667eea !important;
    }
    .st-emotion-cache-16txtl3 h1 {
        font-size: 100px !important;
    }
    section[data-testid="stSidebar"] .stRadio > label {
        font-size: 20px !important;
        font-weight: 600 !important;
        color: #ffffff !important;
        margin-bottom: 8px !important;
    }
</style>
""", unsafe_allow_html=True)


# ── HELPER — load data from DB ────────────────────────
@st.cache_data(ttl=30)  # refresh every 30 seconds
def load_silver():
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql('SELECT * FROM silver', conn)
    conn.close()
    return df

@st.cache_data(ttl=30)
def load_gold():
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql('SELECT * FROM gold', conn)
    conn.close()
    return df

@st.cache_data(ttl=30)
def load_motor():
    try:
        conn = sqlite3.connect(DB_PATH)
        df   = pd.read_sql('SELECT * FROM motor_policies LIMIT 50000', conn)
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()


# ── SIDEBAR ───────────────────────────────────────────
import os
logo_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Chatgpt.png')
if os.path.exists(logo_path):
    st.sidebar.image(logo_path, width=200)
st.sidebar.title("Insurance Platform")  
st.sidebar.divider()

page = st.sidebar.radio("Navigate", [
    "📊 Live Dashboard",
    "➕ Add New Policy",
    "📈 EDA & Analysis",
    "👥 Persona Dashboards",
    "🤖 AI Chatbot",
    "🗄️ Database Viewer",
])


stats = get_stats()


# ════════════════════════════════════════════════════
# PAGE 1 — LIVE DASHBOARD
# ════════════════════════════════════════════════════
if page == "📊 Live Dashboard":
    st.title("📊 Live Insurance Risk Dashboard")
    st.caption("Updates automatically when new policies are added")

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Policies",    f"{stats['total']:,}")
    c2.metric("Claims Filed",      f"{stats['claims']:,}")
    c3.metric("Claim Rate",        f"{stats['claim_rate']}%")
    c4.metric("High Risk Drivers", f"{stats['high_risk']:,}")
    c5.metric("Has Violations",    f"{stats['violations']:,}")

    st.divider()

    df_s = load_silver()
    df_g = load_gold()

    # Row 1 charts
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Claim rate by age group")
        age_data = df_s.groupby('AGE')['OUTCOME'].agg(
            claim_rate='mean', count='count'
        ).reset_index()
        age_data['claim_rate'] = (age_data['claim_rate'] * 100).round(1)
        fig = px.bar(
            age_data, x='AGE', y='claim_rate',
            color='claim_rate',
            color_continuous_scale='RdYlGn_r',
            labels={'claim_rate': 'Claim Rate %', 'AGE': 'Age Group'},
            text='claim_rate'
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Claim rate by income")
        inc_data = df_s.groupby('INCOME')['OUTCOME'].agg(
            claim_rate='mean', count='count'
        ).reset_index()
        inc_data['claim_rate'] = (inc_data['claim_rate'] * 100).round(1)
        inc_data = inc_data.sort_values('claim_rate', ascending=False)
        fig = px.bar(
            inc_data, x='INCOME', y='claim_rate',
            color='claim_rate',
            color_continuous_scale='RdYlGn_r',
            labels={'claim_rate': 'Claim Rate %'},
            text='claim_rate'
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    # Row 2 charts
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Risk distribution")
        risk_counts = df_g['is_high_risk'].value_counts()
        fig = px.pie(
            values = risk_counts.values,
            names  = ['Low Risk', 'High Risk'],
            color_discrete_sequence = ['#00cc44', '#ff4444'],
            hole   = 0.4
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.subheader("Claim rate by driving experience")
        exp_data = df_s.groupby('DRIVING_EXPERIENCE')['OUTCOME'].mean().reset_index()
        exp_data['OUTCOME'] = (exp_data['OUTCOME'] * 100).round(1)
        exp_order = ['0-9y', '10-19y', '20-29y', '30y+']
        exp_data  = exp_data.set_index('DRIVING_EXPERIENCE').reindex(exp_order).reset_index()
        fig = px.line(
            exp_data,
            x='DRIVING_EXPERIENCE', y='OUTCOME',
            markers=True,
            labels={'OUTCOME': 'Claim Rate %', 'DRIVING_EXPERIENCE': 'Experience'},
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    # Auto insights from AI
    st.divider()
    st.subheader("🤖 AI-Generated Insights")
    if st.button("Generate Fresh Insights", type="primary"):
        with st.spinner("Analysing data with Groq AI..."):
            insights = get_auto_insights()
        lines = [l for l in insights.strip().split('\n') if l.strip()]
        for line in lines:
            if line.startswith('INSIGHT'):
                st.markdown(
                    f'<div class="insight-box">{line}</div>',
                    unsafe_allow_html=True
                )


# ════════════════════════════════════════════════════
# PAGE 2 — ADD NEW POLICY
# ════════════════════════════════════════════════════
elif page == "➕ Add New Policy":
    st.title("➕ Add New Insurance Policy")
    st.caption("Fill the form → pipeline runs → ML scores → AI explains")

    with st.form("policy_form"):

        st.subheader("👤 Driver Information")
        c1, c2, c3 = st.columns(3)
        age        = c1.selectbox("Age Group",   ["16-25","26-39","40-64","65+"])
        gender     = c2.selectbox("Gender",      ["male","female"])
        race       = c3.selectbox("Race",        ["majority","minority"])

        c4, c5, c6 = st.columns(3)
        experience = c4.selectbox("Driving Experience", ["0-9y","10-19y","20-29y","30y+"])
        education  = c5.selectbox("Education",   ["none","high school","university"])
        income     = c6.selectbox("Income",      ["poverty","working class","middle class","upper class"])

        st.subheader("💰 Financial Details")
        c7, c8, c9 = st.columns(3)
        credit     = c7.slider("Credit Score", 0.0, 1.0, 0.5, 0.01)
        married    = c8.selectbox("Married",   [0,1], format_func=lambda x: "Yes" if x else "No")
        children   = c9.selectbox("Children",  [0,1], format_func=lambda x: "Yes" if x else "No")

        st.subheader("🚗 Vehicle Details")
        c10, c11, c12 = st.columns(3)
        vehicle_type  = c10.selectbox("Vehicle Type",  ["sedan","suv"])
        vehicle_year  = c11.selectbox("Vehicle Year",  ["before 2015","after 2015"])
        ownership     = c12.selectbox("Owns Vehicle",  [1,0], format_func=lambda x: "Yes" if x else "No")

        st.subheader("⚠️ Driving History")
        c13, c14, c15, c16 = st.columns(4)
        mileage   = c13.number_input("Annual Mileage",     1000, 30000, 12000, 500)
        speeding  = c14.number_input("Speeding Violations",0, 20, 0)
        duis      = c15.number_input("DUIs",               0, 10, 0)
        accidents = c16.number_input("Past Accidents",     0, 20, 0)

        postal  = st.number_input("Postal Code", 10000, 99999, 10238)
        outcome = st.selectbox(
            "Did they file a claim?",
            [0,1],
            format_func=lambda x: "Yes — filed a claim (1)" if x else "No — no claim (0)"
        )

        submitted = st.form_submit_button(
            "🚀 Submit Policy & Get Risk Score",
            type="primary",
            use_container_width=True
        )

    # ── AFTER FORM SUBMIT ─────────────────────────────
    if submitted:
        row_dict = {
            'AGE'                : age,
            'GENDER'             : gender,
            'RACE'               : race,
            'DRIVING_EXPERIENCE' : experience,
            'EDUCATION'          : education,
            'INCOME'             : income,
            'CREDIT_SCORE'       : credit,
            'VEHICLE_OWNERSHIP'  : ownership,
            'VEHICLE_YEAR'       : vehicle_year,
            'MARRIED'            : married,
            'CHILDREN'           : children,
            'POSTAL_CODE'        : postal,
            'ANNUAL_MILEAGE'     : mileage,
            'VEHICLE_TYPE'       : vehicle_type,
            'SPEEDING_VIOLATIONS': speeding,
            'DUIS'               : duis,
            'PAST_ACCIDENTS'     : accidents,
            'OUTCOME'            : outcome,
        }

        # Step 1 — Run through pipeline
        with st.spinner("Running pipeline: Bronze → Silver → Gold..."):
            row_id = run_single_row_pipeline(row_dict)
        st.success(f"Policy saved to database — row ID: {row_id}")

        # Step 2 — ML Prediction
        with st.spinner("ML model scoring this policy..."):
            result = predict_claim(row_dict)

        st.divider()
        st.subheader("🎯 ML Risk Assessment Result")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Claim Probability", result['claim_percent'])
        r2.metric("Risk Level",        result['risk_level'])
        r3.metric("Risk Score",        result['risk_score'])
        r4.metric("Confidence",        result['confidence'])

        # Risk level colour box
        risk_class = f"risk-{result['risk_level'].lower()}"
        st.markdown(
            f'<div class="{risk_class}"><h3>{result["risk_level"]} RISK — '
            f'{result["claim_percent"]} chance of claim</h3></div>',
            unsafe_allow_html=True
        )

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode  = "gauge+number",
            value = result['claim_probability'] * 100,
            title = {'text': "Claim Probability %"},
            gauge = {
                'axis' : {'range': [0, 100]},
                'bar'  : {'color': "darkblue"},
                'steps': [
                    {'range': [0,  35], 'color': '#00cc44'},
                    {'range': [35, 65], 'color': '#ffaa00'},
                    {'range': [65,100], 'color': '#ff4444'},
                ],
                'threshold': {
                    'line' : {'color': "black", 'width': 4},
                    'value': result['claim_probability'] * 100
                }
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

        # Risk reasons
        st.subheader("📋 Risk Factors Identified")
        for reason in result['reasons']:
            st.warning(f"⚠️ {reason}")

        st.info(f"💡 Recommendation: {result['recommendation']}")

        # Step 3 — AI Explanation
        st.subheader("🤖 AI Explanation (Groq + Llama3)")
        with st.spinner("AI generating detailed explanation..."):
            explanation = get_policy_explanation(row_dict, result)
        st.write(explanation)

        # Refresh sidebar stats
        st.cache_data.clear()


# ════════════════════════════════════════════════════
# PAGE 3 — EDA & ANALYSIS
# ════════════════════════════════════════════════════
elif page == "📈 EDA & Analysis":
    st.title("📈 Exploratory Data Analysis")

    df_s = load_silver()
    df_g = load_gold()

    tab1, tab2, tab3 = st.tabs(["Distribution", "Correlations", "Data Quality"])

    with tab1:
        st.subheader("Distribution of key columns")
        col = st.selectbox("Select column", [
            'ANNUAL_MILEAGE', 'CREDIT_SCORE',
            'SPEEDING_VIOLATIONS', 'PAST_ACCIDENTS', 'DUIS'
        ])
        fig = px.histogram(df_s, x=col, color='OUTCOME',
                           barmode='overlay', nbins=40,
                           labels={'OUTCOME': 'Claimed'})
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Claim rate by vehicle type and gender")
        vg = df_s.groupby(['VEHICLE_TYPE','GENDER'])['OUTCOME'].mean().reset_index()
        vg['OUTCOME'] = (vg['OUTCOME'] * 100).round(1)
        fig2 = px.bar(vg, x='VEHICLE_TYPE', y='OUTCOME',
                      color='GENDER', barmode='group',
                      labels={'OUTCOME': 'Claim Rate %'})
        st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        st.subheader("Feature correlation with OUTCOME")
        corr_cols = [
            'age_encoded','experience_encoded','education_encoded',
            'income_encoded','gender_male','credit_score_norm',
            'mileage_norm','basic_risk_score','SPEEDING_VIOLATIONS',
            'DUIS','PAST_ACCIDENTS','MARRIED','CHILDREN','OUTCOME'
        ]
        corr = df_g[corr_cols].corr()['OUTCOME'].drop('OUTCOME').sort_values()
        fig  = px.bar(
            x=corr.values, y=corr.index,
            orientation='h',
            color=corr.values,
            color_continuous_scale='RdYlGn',
            labels={'x': 'Correlation', 'y': 'Feature'},
            title='Correlation with OUTCOME (claim filed)'
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("Data quality report")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total rows",       f"{len(df_s):,}")
        c2.metric("Missing values",   f"{df_s.isnull().sum().sum()}")
        c3.metric("Outlier rows",     f"{df_s['mileage_outlier_flag'].sum()}")

        st.subheader("Column data types and null counts")
        quality_df = pd.DataFrame({
            'Column'      : df_s.columns,
            'Type'        : df_s.dtypes.values,
            'Null Count'  : df_s.isnull().sum().values,
            'Unique Values': df_s.nunique().values
        })
        st.dataframe(quality_df, use_container_width=True)


# ════════════════════════════════════════════════════
# PAGE 4 — PERSONA DASHBOARDS
# ════════════════════════════════════════════════════
elif page == "👥 Persona Dashboards":
    st.title("👥 Persona Dashboards")

    persona = st.selectbox("Select Persona", [
        "🔍 Underwriter — Risk Assessment",
        "📊 Actuary — Loss Analysis",
        "🚗 Customer — My Risk Profile",
    ])

    df_s = load_silver()
    df_g = load_gold()

    # ── UNDERWRITER ───────────────────────────────────
    if "Underwriter" in persona:
        st.subheader("🔍 Underwriter Dashboard")
        st.caption("Focus: Which profiles to accept, reject, or charge higher premiums")

        c1, c2, c3 = st.columns(3)
        c1.metric("High Risk Policies", f"{df_g['is_high_risk'].sum():,}")
        c2.metric("Violation Rate",     f"{df_g['has_violations'].mean()*100:.1f}%")
        c3.metric("Avg Risk Score",     f"{df_g['basic_risk_score'].mean():.2f}")

        col1, col2 = st.columns(2)
        with col1:
            risk_age = df_s.groupby('AGE')['OUTCOME'].mean().reset_index()
            risk_age['OUTCOME'] = (risk_age['OUTCOME']*100).round(1)
            fig = px.bar(risk_age, x='AGE', y='OUTCOME',
                         title='Claim Rate by Age — Underwriting Guide',
                         color='OUTCOME', color_continuous_scale='RdYlGn_r',
                         labels={'OUTCOME': 'Claim Rate %'})
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            risk_exp = df_s.groupby('DRIVING_EXPERIENCE')['OUTCOME'].mean().reset_index()
            risk_exp['OUTCOME'] = (risk_exp['OUTCOME']*100).round(1)
            fig = px.bar(risk_exp, x='DRIVING_EXPERIENCE', y='OUTCOME',
                         title='Claim Rate by Experience',
                         color='OUTCOME', color_continuous_scale='RdYlGn_r',
                         labels={'OUTCOME': 'Claim Rate %'})
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("High risk segment breakdown")
        high_risk_df = df_s[df_g['is_high_risk'] == 1]
        st.dataframe(
            high_risk_df[['AGE','GENDER','INCOME','SPEEDING_VIOLATIONS',
                          'DUIS','PAST_ACCIDENTS','OUTCOME']].head(20),
            use_container_width=True
        )

    # ── ACTUARY ───────────────────────────────────────
    elif "Actuary" in persona:
        st.subheader("📊 Actuary Dashboard")
        st.caption("Focus: Loss ratios, expected claims, premium adequacy")

        total  = len(df_s)
        claims = df_s['OUTCOME'].sum()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Policies",  f"{total:,}")
        c2.metric("Total Claims",    f"{int(claims):,}")
        c3.metric("Loss Frequency",  f"{claims/total*100:.1f}%")
        c4.metric("Avg Risk Score",  f"{df_g['basic_risk_score'].mean():.2f}")

        col1, col2 = st.columns(2)
        with col1:
            inc_claims = df_s.groupby('INCOME').agg(
                total=('OUTCOME','count'),
                claims=('OUTCOME','sum')
            ).reset_index()
            inc_claims['loss_rate'] = (inc_claims['claims']/inc_claims['total']*100).round(1)
            fig = px.bar(inc_claims, x='INCOME', y='loss_rate',
                         title='Loss Rate by Income Segment',
                         color='loss_rate', color_continuous_scale='RdYlGn_r',
                         labels={'loss_rate':'Loss Rate %'})
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            scatter_data = df_g.sample(min(1000, len(df_g)))
            fig = px.scatter(
                scatter_data,
                x='credit_score_norm', y='basic_risk_score',
                color='OUTCOME',
                title='Credit Score vs Risk Score',
                labels={
                    'credit_score_norm': 'Credit Score (normalised)',
                    'basic_risk_score' : 'Risk Score',
                    'OUTCOME'          : 'Claimed'
                },
                color_discrete_map={0:'green', 1:'red'}
            )
            st.plotly_chart(fig, use_container_width=True)

        # Motor data analysis
        df_m = load_motor()
        if not df_m.empty:
            st.subheader("Motor Vehicle Historical Analysis (2014-2018)")
            col3, col4 = st.columns(2)
            with col3:
                top_makes = df_m.groupby('MAKE').agg(
                    count=('CLAIM_PAID','count'),
                    avg_premium=('PREMIUM','mean'),
                    claim_rate=('HAS_CLAIM','mean')
                ).reset_index().nlargest(10,'count')
                top_makes['claim_rate'] = (top_makes['claim_rate']*100).round(1)
                fig = px.bar(top_makes, x='MAKE', y='claim_rate',
                             title='Top 10 Makes — Claim Rate',
                             color='claim_rate',
                             color_continuous_scale='RdYlGn_r')
                st.plotly_chart(fig, use_container_width=True)

            with col4:
                veh_type = df_m.groupby('TYPE_VEHICLE').agg(
                    count=('CLAIM_PAID','count'),
                    avg_premium=('PREMIUM','mean')
                ).reset_index().nlargest(8,'count')
                fig = px.bar(veh_type, x='TYPE_VEHICLE', y='avg_premium',
                             title='Average Premium by Vehicle Type',
                             color='avg_premium',
                             color_continuous_scale='Blues')
                st.plotly_chart(fig, use_container_width=True)

    # ── CUSTOMER ──────────────────────────────────────
    elif "Customer" in persona:
        st.subheader("🚗 Customer Risk Self-Assessment")
        st.caption("Find out your personal risk profile")

        with st.form("customer_form"):
            c1, c2 = st.columns(2)
            age        = c1.selectbox("Your Age Group",         ["16-25","26-39","40-64","65+"])
            experience = c2.selectbox("Driving Experience",     ["0-9y","10-19y","20-29y","30y+"])
            c3, c4     = st.columns(2)
            vehicle    = c3.selectbox("Vehicle Type",           ["sedan","suv"])
            veh_year   = c4.selectbox("Vehicle Year",           ["before 2015","after 2015"])
            c5, c6, c7 = st.columns(3)
            speeding   = c5.number_input("Speeding Violations", 0, 20, 0)
            duis       = c6.number_input("DUIs",                0, 5,  0)
            accidents  = c7.number_input("Past Accidents",      0, 10, 0)
            credit     = st.slider("Your Credit Score",         0.0, 1.0, 0.5, 0.01)
            check       = st.form_submit_button("Check My Risk", type="primary")

        if check:
            row = {
                'AGE': age, 'GENDER': 'male',
                'DRIVING_EXPERIENCE': experience,
                'EDUCATION': 'high school', 'INCOME': 'working class',
                'CREDIT_SCORE': credit, 'ANNUAL_MILEAGE': 12000,
                'VEHICLE_TYPE': vehicle, 'VEHICLE_YEAR': veh_year,
                'SPEEDING_VIOLATIONS': speeding, 'DUIS': duis,
                'PAST_ACCIDENTS': accidents, 'MARRIED': 0, 'CHILDREN': 0,
            }
            result = predict_claim(row)

            if result['risk_level'] == 'High':
                st.error(f"⚠️ Your risk level is HIGH — {result['claim_percent']} chance of claim")
            elif result['risk_level'] == 'Medium':
                st.warning(f"⚡ Your risk level is MEDIUM — {result['claim_percent']} chance of claim")
            else:
                st.success(f"✅ Your risk level is LOW — {result['claim_percent']} chance of claim")

            for reason in result['reasons']:
                st.write(f"• {reason}")
            st.info(f"💡 {result['recommendation']}")


# ════════════════════════════════════════════════════
# PAGE 5 — AI CHATBOT
# ════════════════════════════════════════════════════
elif page == "🤖 AI Chatbot":
    st.title("🤖 Insurance AI Analyst")
    st.caption("Powered by Groq + Llama3 — Ask anything about your data")

    # Init chat history in session state
    if 'messages' not in st.session_state:
        st.session_state.messages = []
        st.session_state.messages.append({
            "role"   : "assistant",
            "content": "Hello! I am your Insurance AI Analyst powered by Groq + Llama3. I have live access to your entire insurance database. Ask me anything — claim rates, risk factors, trends, or recommendations!"
        })

    # Show suggested questions
    st.subheader("💡 Suggested questions")
    col1, col2, col3 = st.columns(3)
    q1 = col1.button("What is the overall claim rate?")
    q2 = col2.button("Which age group is most risky?")
    q3 = col3.button("What are the top risk factors?")
    col4, col5, col6 = st.columns(3)
    q4 = col4.button("How does income affect claims?")
    q5 = col5.button("Compare sedan vs SUV claim rates")
    q6 = col6.button("Give me 3 recommendations")

    # Handle suggested question clicks
    auto_q = None
    if q1: auto_q = "What is the overall claim rate?"
    if q2: auto_q = "Which age group is most risky?"
    if q3: auto_q = "What are the top risk factors?"
    if q4: auto_q = "How does income affect claims?"
    if q5: auto_q = "Compare sedan vs SUV claim rates"
    if q6: auto_q = "Give me 3 recommendations to reduce claims"

    st.divider()

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg['role']):
            st.write(msg['content'])

    # Handle auto question from buttons
    if auto_q:
        st.session_state.messages.append({
            "role": "user", "content": auto_q
        })
        with st.chat_message("user"):
            st.write(auto_q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = ask_bot(auto_q)
            st.write(response)
        st.session_state.messages.append({
            "role": "assistant", "content": response
        })

    # Text input for custom questions
    user_input = st.chat_input("Ask anything about your insurance data...")
    if user_input:
        st.session_state.messages.append({
            "role": "user", "content": user_input
        })
        with st.chat_message("user"):
            st.write(user_input)
        with st.chat_message("assistant"):
            with st.spinner("Analysing data..."):
                response = ask_bot(user_input)
            st.write(response)
        st.session_state.messages.append({
            "role": "assistant", "content": response
        })

    # Reset button
    if st.button("🔄 Clear conversation"):
        st.session_state.messages = []
        ask_bot("", reset=True)
        st.rerun()


# ════════════════════════════════════════════════════
# PAGE 6 — DATABASE VIEWER
# ════════════════════════════════════════════════════
elif page == "🗄️ Database Viewer":
    st.title("🗄️ Database Viewer")
    st.caption("Browse all tables in the insurance database live")

    conn   = sqlite3.connect(DB_PATH)
    tables = ['raw_policies','bronze','silver','gold','motor_policies','pipeline_log']

    col1, col2 = st.columns(2)
    table = col1.selectbox("Select table", tables)
    limit = col2.slider("Rows to show", 5, 200, 20)

    try:
        df    = pd.read_sql(f'SELECT * FROM {table} LIMIT {limit}', conn)
        count = conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
        conn.close()

        st.metric("Total rows in table", f"{count:,}")
        st.dataframe(df, use_container_width=True)

        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label     = f"Download {table} as CSV",
            data      = csv,
            file_name = f"{table}.csv",
            mime      = "text/csv"
        )
    except Exception as e:
        st.error(f"Could not load table: {e}")
        conn.close()