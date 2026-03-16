# ============================================================
# AI Business Intelligence & KPI Monitoring Platform
# Multi-Agent Agentic AI System with LangGraph + Groq + Serper
# ============================================================
# Run in Google Colab — pip installs are included below.
# ============================================================

# ── 0. INSTALL DEPENDENCIES ─────────────────────────────────
import subprocess, sys

def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

for pkg in [
    "langgraph",
    "langchain",
    "langchain-groq",
    "langchain-community",
    "faiss-cpu",
    "gradio>=4.0",
    "pandas",
    "numpy",
    "scikit-learn",
    "plotly",
    "openpyxl",
    "requests",
    "python-dotenv",
]:
    install(pkg)

print("✅ All dependencies installed.")

# ── 1. IMPORTS ───────────────────────────────────────────────
import os, json, io, warnings, textwrap
from datetime import datetime, timedelta
from typing import TypedDict, Annotated, List, Dict, Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import gradio as gr
import requests

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FakeEmbeddings   # swap for real embeddings if desired
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langgraph.graph import StateGraph, END
import operator

warnings.filterwarnings("ignore")

# ── 2. CONFIGURATION ─────────────────────────────────────────
# 🔑 Set your API keys here OR via environment variables
GROQ_API_KEY   = os.getenv("GROQ_API_KEY",   "YOUR_GROQ_API_KEY_HERE")
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "YOUR_SERPER_API_KEY_HERE")

LLM_MODEL = "llama-3.1-8b-instant"

# Initialise LLM
def get_llm():
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model_name=LLM_MODEL,
        temperature=0.3,
        max_tokens=2048,
    )

# ── 3. VECTOR STORE (FAISS) ──────────────────────────────────
_vector_store: Optional[FAISS] = None

def get_vector_store() -> FAISS:
    global _vector_store
    if _vector_store is None:
        embeddings = FakeEmbeddings(size=384)
        _vector_store = FAISS.from_texts(
            ["Business intelligence platform initialized."],
            embeddings,
        )
    return _vector_store

def store_in_vector_db(text: str, metadata: dict = {}):
    vs = get_vector_store()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(text)
    vs.add_texts(chunks, metadatas=[metadata] * len(chunks))

def retrieve_from_vector_db(query: str, k: int = 3) -> str:
    vs = get_vector_store()
    docs = vs.similarity_search(query, k=k)
    return "\n".join([d.page_content for d in docs])

# ── 4. SERPER API ────────────────────────────────────────────
def search_web(query: str, num: int = 5) -> List[Dict]:
    """Call Serper API; returns list of result dicts."""
    if SERPER_API_KEY == "YOUR_SERPER_API_KEY_HERE":
        return [{"title": "Mock Result", "snippet": f"Simulated market intelligence for: {query}", "link": "https://example.com"}]
    url = "https://google.serper.dev/search"
    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    payload = {"q": query, "num": num}
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=10)
        r.raise_for_status()
        data = r.json()
        return data.get("organic", [])[:num]
    except Exception as e:
        return [{"title": "Search Error", "snippet": str(e), "link": ""}]

# ── 5. SAMPLE DATA GENERATOR ─────────────────────────────────
def generate_sample_data(dashboard_type: str = "Sales Analytics", days: int = 90) -> pd.DataFrame:
    """Generate realistic synthetic business KPI data."""
    np.random.seed(42)
    dates = pd.date_range(end=datetime.today(), periods=days, freq="D")

    base_revenue  = 50_000
    base_users    = 1_000
    base_cac      = 45
    base_clv      = 380
    base_churn    = 0.03
    base_conv     = 0.025

    trend = np.linspace(0, 0.25, days)
    noise = np.random.normal(0, 0.05, days)

    # Inject deliberate anomaly in last 10 days
    anomaly_mask = np.zeros(days)
    anomaly_mask[-10:-7] = -0.25   # sudden revenue drop
    anomaly_mask[-5:-3]  =  0.20   # spike

    df = pd.DataFrame({
        "date":               dates,
        "revenue":            (base_revenue * (1 + trend + noise + anomaly_mask)).clip(min=1000).round(2),
        "new_customers":      (base_users   * (1 + 0.5*trend + noise)).clip(min=10).astype(int),
        "churn_rate":         (base_churn   * (1 - 0.3*trend + 0.5*noise)).clip(0.005, 0.12).round(4),
        "conversion_rate":    (base_conv    * (1 + 0.4*trend + noise)).clip(0.005, 0.08).round(4),
        "cac":                (base_cac     * (1 - 0.2*trend + 0.4*noise)).clip(min=10).round(2),
        "clv":                (base_clv     * (1 + 0.3*trend + noise)).clip(min=50).round(2),
        "marketing_spend":    np.random.uniform(5_000, 20_000, days).round(2),
        "sessions":           np.random.randint(5_000, 25_000, days),
        "bounce_rate":        np.random.uniform(0.30, 0.65, days).round(3),
    })

    df["marketing_roi"] = ((df["revenue"] - df["marketing_spend"]) / df["marketing_spend"]).round(3)
    df["avg_order_value"] = (df["revenue"] / df["new_customers"].clip(min=1)).round(2)
    df["revenue_growth"]  = df["revenue"].pct_change().fillna(0).round(4)

    if dashboard_type == "Marketing Performance":
        df["ad_impressions"] = np.random.randint(50_000, 200_000, days)
        df["ctr"]            = np.random.uniform(0.01, 0.05, days).round(4)
        df["cpc"]            = np.random.uniform(0.5, 3.5, days).round(2)

    elif dashboard_type == "Financial Analytics":
        df["gross_margin"]  = np.random.uniform(0.40, 0.70, days).round(3)
        df["ebitda"]        = (df["revenue"] * df["gross_margin"] * 0.6).round(2)
        df["burn_rate"]     = np.random.uniform(20_000, 60_000, days).round(2)

    return df

# ── 6. LANGGRAPH STATE ───────────────────────────────────────
class BIAgentState(TypedDict):
    raw_data:         Optional[pd.DataFrame]
    processed_data:   Optional[pd.DataFrame]
    kpi_metrics:      Optional[Dict]
    trend_insights:   Optional[Dict]
    anomalies:        Optional[Dict]
    risk_forecast:    Optional[Dict]
    market_intel:     Optional[Dict]
    strategic_rec:    Optional[Dict]
    executive_report: Optional[str]
    messages:         List[str]
    dashboard_type:   str
    time_range:       str
    error:            Optional[str]

# ── 7. AGENT IMPLEMENTATIONS ──────────────────────────────────

# 7-A  Data Ingestion Agent
def data_ingestion_agent(state: BIAgentState) -> BIAgentState:
    try:
        df = state.get("raw_data")
        if df is None or df.empty:
            days_map = {"Last 7 Days": 7, "Last 30 Days": 30, "Last Quarter": 90, "Last Year": 365}
            days = days_map.get(state.get("time_range", "Last 30 Days"), 30)
            df = generate_sample_data(state.get("dashboard_type", "Sales Analytics"), days)

        # Clean
        df = df.dropna(how="all")
        df = df.ffill().bfill()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            q1, q3 = df[col].quantile([0.01, 0.99])
            df[col] = df[col].clip(q1, q3)

        state["processed_data"] = df
        state["messages"] = state.get("messages", []) + [
            f"✅ Data Ingestion Agent: Processed {len(df)} rows × {len(df.columns)} columns."
        ]
    except Exception as e:
        state["error"] = f"Data Ingestion Error: {e}"
    return state

# 7-B  KPI Calculation Agent
def kpi_calculation_agent(state: BIAgentState) -> BIAgentState:
    try:
        df = state["processed_data"]
        latest = df.iloc[-1]
        prev30 = df.iloc[-30:] if len(df) >= 30 else df

        def pct_change_period(col):
            if len(df) >= 14:
                return ((df[col].iloc[-1] - df[col].iloc[-14]) / df[col].iloc[-14] * 100).round(2)
            return 0.0

        kpis = {
            "total_revenue":         round(df["revenue"].sum(), 2),
            "avg_daily_revenue":     round(df["revenue"].mean(), 2),
            "latest_revenue":        round(float(latest["revenue"]), 2),
            "revenue_growth_rate":   pct_change_period("revenue"),
            "total_new_customers":   int(df["new_customers"].sum()),
            "avg_churn_rate":        round(float(df["churn_rate"].mean()) * 100, 2),
            "latest_churn_rate":     round(float(latest["churn_rate"]) * 100, 2),
            "avg_conversion_rate":   round(float(df["conversion_rate"].mean()) * 100, 2),
            "avg_cac":               round(float(df["cac"].mean()), 2),
            "avg_clv":               round(float(df["clv"].mean()), 2),
            "avg_marketing_roi":     round(float(df["marketing_roi"].mean()) * 100, 2),
            "avg_order_value":       round(float(df["avg_order_value"].mean()), 2),
            "total_sessions":        int(df["sessions"].sum()) if "sessions" in df.columns else 0,
            "avg_bounce_rate":       round(float(df["bounce_rate"].mean()) * 100, 2) if "bounce_rate" in df.columns else 0,
            "clv_to_cac_ratio":      round(float(df["clv"].mean() / df["cac"].mean()), 2),
            "period_days":           len(df),
        }

        state["kpi_metrics"] = kpis
        state["messages"] = state.get("messages", []) + [
            f"✅ KPI Calculation Agent: Computed {len(kpis)} KPI metrics."
        ]
    except Exception as e:
        state["error"] = f"KPI Calculation Error: {e}"
    return state

# 7-C  Trend Analysis Agent
def trend_analysis_agent(state: BIAgentState) -> BIAgentState:
    try:
        df = state["processed_data"]
        llm = get_llm()

        def linear_trend(series):
            x = np.arange(len(series)).reshape(-1, 1)
            y = series.values
            model = LinearRegression().fit(x, y)
            slope = model.coef_[0]
            r2    = model.score(x, y.reshape(-1, 1) if y.ndim == 1 else y)
            return round(float(slope), 4), round(float(r2), 4)

        revenue_slope, revenue_r2   = linear_trend(df["revenue"])
        churn_slope,   churn_r2     = linear_trend(df["churn_rate"])
        conv_slope,    conv_r2      = linear_trend(df["conversion_rate"])

        trend_summary = f"""
Revenue trend slope: {revenue_slope}, R²: {revenue_r2}
Churn rate trend slope: {churn_slope}, R²: {churn_r2}
Conversion rate trend slope: {conv_slope}, R²: {conv_r2}
Period: {len(df)} days
KPIs: {json.dumps(state['kpi_metrics'], indent=2)}
"""
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="You are a senior business analyst. Analyze KPI trends and provide concise insights."),
            HumanMessage(content=f"Analyze these business trends:\n{trend_summary}\nProvide 4-5 key trend insights in bullet points.")
        ])
        response = llm.invoke(prompt.format_messages())
        insights_text = response.content

        state["trend_insights"] = {
            "revenue_slope":    revenue_slope,
            "churn_slope":      churn_slope,
            "conv_slope":       conv_slope,
            "revenue_r2":       revenue_r2,
            "ai_insights":      insights_text,
            "trend_direction":  "📈 Positive" if revenue_slope > 0 else "📉 Negative",
        }
        store_in_vector_db(insights_text, {"type": "trend_analysis", "date": str(datetime.today().date())})
        state["messages"] = state.get("messages", []) + ["✅ Trend Analysis Agent: Trends analyzed with AI insights."]
    except Exception as e:
        state["error"] = f"Trend Analysis Error: {e}"
    return state

# 7-D  Anomaly Detection Agent
def anomaly_detection_agent(state: BIAgentState) -> BIAgentState:
    try:
        df = state["processed_data"]
        features = ["revenue", "churn_rate", "conversion_rate", "cac"]
        feature_data = df[features].fillna(0)

        scaler = StandardScaler()
        scaled = scaler.fit_transform(feature_data)

        model = IsolationForest(contamination=0.08, random_state=42, n_estimators=100)
        df["anomaly_score"] = model.fit_predict(scaled)
        df["anomaly_score_raw"] = model.score_samples(scaled)

        anomaly_rows = df[df["anomaly_score"] == -1].copy()
        alerts = []

        for _, row in anomaly_rows.iterrows():
            date_str = str(row["date"])[:10] if "date" in row.index else "Unknown"
            for feat in features:
                mean_val = df[feat].mean()
                z = (row[feat] - mean_val) / (df[feat].std() + 1e-9)
                if abs(z) > 2:
                    direction = "📈 spike" if z > 0 else "📉 drop"
                    alerts.append({
                        "date":      date_str,
                        "metric":    feat,
                        "value":     round(float(row[feat]), 4),
                        "z_score":   round(float(z), 2),
                        "direction": direction,
                        "severity":  "🔴 High" if abs(z) > 3 else "🟡 Medium",
                    })

        # Recent revenue change alert
        if len(df) >= 7:
            recent_rev = df["revenue"].iloc[-7:].mean()
            prior_rev  = df["revenue"].iloc[-14:-7].mean() if len(df) >= 14 else recent_rev
            pct = (recent_rev - prior_rev) / (prior_rev + 1e-9) * 100
            if abs(pct) > 10:
                alerts.append({
                    "date":      str(df["date"].iloc[-1])[:10],
                    "metric":    "revenue",
                    "value":     round(float(recent_rev), 2),
                    "z_score":   round(float(pct / 10), 2),
                    "direction": f"{'📈 spike' if pct > 0 else '📉 drop'} ({pct:.1f}%)",
                    "severity":  "🔴 High" if abs(pct) > 20 else "🟡 Medium",
                })

        state["anomalies"] = {
            "total_anomalies": len(anomaly_rows),
            "alerts":          alerts[:10],
            "anomaly_dates":   [str(d)[:10] for d in anomaly_rows["date"].tolist()],
        }
        state["processed_data"] = df
        state["messages"] = state.get("messages", []) + [
            f"✅ Anomaly Detection Agent: Found {len(anomaly_rows)} anomalous data points, {len(alerts)} alerts."
        ]
    except Exception as e:
        state["error"] = f"Anomaly Detection Error: {e}"
    return state

# 7-E  Predictive Risk Forecasting Agent
def risk_forecasting_agent(state: BIAgentState) -> BIAgentState:
    try:
        df = state["processed_data"]
        llm = get_llm()

        def forecast_next(series, periods=30):
            x = np.arange(len(series)).reshape(-1, 1)
            y = series.values
            model = LinearRegression().fit(x, y)
            future_x = np.arange(len(series), len(series) + periods).reshape(-1, 1)
            return model.predict(future_x)

        rev_forecast   = forecast_next(df["revenue"],         30)
        churn_forecast = forecast_next(df["churn_rate"],      30)
        conv_forecast  = forecast_next(df["conversion_rate"], 30)

        rev_risk   = "HIGH"   if rev_forecast[-1]   < df["revenue"].mean()         * 0.85 else "MEDIUM" if rev_forecast[-1] < df["revenue"].mean() * 0.95 else "LOW"
        churn_risk = "HIGH"   if churn_forecast[-1] > df["churn_rate"].mean()      * 1.20 else "MEDIUM" if churn_forecast[-1] > df["churn_rate"].mean() * 1.05 else "LOW"
        conv_risk  = "MEDIUM" if conv_forecast[-1]  < df["conversion_rate"].mean() * 0.90 else "LOW"

        risk_context = f"""
Forecasted average revenue next 30 days: ${rev_forecast.mean():.2f} (current avg: ${df['revenue'].mean():.2f})
Forecasted churn rate: {churn_forecast.mean()*100:.2f}% (current: {df['churn_rate'].mean()*100:.2f}%)
Forecasted conversion rate: {conv_forecast.mean()*100:.2f}% (current: {df['conversion_rate'].mean()*100:.2f}%)
Revenue risk level: {rev_risk}
Churn risk level: {churn_risk}
"""
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="You are a predictive analytics expert. Assess business risks from forecasted KPI data."),
            HumanMessage(content=f"Based on this 30-day forecast:\n{risk_context}\nProvide risk assessment with probability scores (0-100%) and mitigation strategies in 4-5 bullet points.")
        ])
        response = llm.invoke(prompt.format_messages())

        state["risk_forecast"] = {
            "revenue_forecast_avg":    round(float(rev_forecast.mean()), 2),
            "churn_forecast_avg":      round(float(churn_forecast.mean() * 100), 2),
            "conv_forecast_avg":       round(float(conv_forecast.mean() * 100), 2),
            "revenue_risk":            rev_risk,
            "churn_risk":              churn_risk,
            "conv_risk":               conv_risk,
            "revenue_forecast_series": rev_forecast.tolist(),
            "churn_forecast_series":   churn_forecast.tolist(),
            "ai_risk_analysis":        response.content,
            "overall_risk_score":      75 if rev_risk == "HIGH" else (55 if rev_risk == "MEDIUM" else 30),
        }
        state["messages"] = state.get("messages", []) + ["✅ Risk Forecasting Agent: 30-day KPI risk forecast generated."]
    except Exception as e:
        state["error"] = f"Risk Forecasting Error: {e}"
    return state

# 7-F  Market Intelligence Agent
def market_intelligence_agent(state: BIAgentState) -> BIAgentState:
    try:
        llm = get_llm()
        dt   = state.get("dashboard_type", "Sales Analytics")
        queries = [
            f"{dt} industry trends 2024 2025",
            f"business KPI benchmarks {dt.lower()} market",
            f"competitor strategies {dt.lower()} growth tactics",
        ]

        all_results = []
        for q in queries:
            results = search_web(q, num=3)
            all_results.extend(results)

        snippets = "\n".join([f"• {r.get('title','')}: {r.get('snippet','')}" for r in all_results[:8]])

        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="You are a market intelligence analyst. Synthesize web search results into actionable business intelligence."),
            HumanMessage(content=f"Dashboard type: {dt}\n\nSearch results:\n{snippets}\n\nProvide:\n1. Top 3 industry trends\n2. Key competitor strategies\n3. Market opportunities\n4. Emerging market signals\nFormat as structured bullet points.")
        ])
        response = llm.invoke(prompt.format_messages())
        intel_text = response.content

        store_in_vector_db(intel_text, {"type": "market_intelligence", "dashboard_type": dt})

        state["market_intel"] = {
            "raw_results": all_results[:6],
            "ai_synthesis": intel_text,
            "queries_used": queries,
            "sources_count": len(all_results),
        }
        state["messages"] = state.get("messages", []) + [f"✅ Market Intelligence Agent: Gathered {len(all_results)} market signals."]
    except Exception as e:
        state["error"] = f"Market Intelligence Error: {e}"
    return state

# 7-G  AI CEO Decision Assistant Agent
def ceo_decision_agent(state: BIAgentState) -> BIAgentState:
    try:
        llm = get_llm()
        kpis      = state.get("kpi_metrics", {})
        anomalies = state.get("anomalies", {})
        risks     = state.get("risk_forecast", {})
        market    = state.get("market_intel", {})
        trends    = state.get("trend_insights", {})

        context = f"""
BUSINESS PERFORMANCE SUMMARY:
- Total Revenue: ${kpis.get('total_revenue', 0):,.2f}
- Revenue Growth (14d): {kpis.get('revenue_growth_rate', 0)}%
- Avg Customer Churn: {kpis.get('avg_churn_rate', 0)}%
- Conversion Rate: {kpis.get('avg_conversion_rate', 0)}%
- CAC: ${kpis.get('avg_cac', 0)} | CLV: ${kpis.get('avg_clv', 0)}
- CLV/CAC Ratio: {kpis.get('clv_to_cac_ratio', 0)}x
- Marketing ROI: {kpis.get('avg_marketing_roi', 0)}%

DETECTED ANOMALIES: {anomalies.get('total_anomalies', 0)} anomalous periods
{chr(10).join([f"- {a['date']}: {a['metric']} {a['direction']} (Severity: {a['severity']})" for a in anomalies.get('alerts', [])[:4]])}

RISK FORECAST (30 days):
- Revenue Risk: {risks.get('revenue_risk', 'N/A')}
- Churn Risk: {risks.get('churn_risk', 'N/A')}
- Overall Risk Score: {risks.get('overall_risk_score', 50)}/100

TREND DIRECTION: {trends.get('trend_direction', 'N/A')}

MARKET CONTEXT:
{market.get('ai_synthesis', 'No market data available.')[:600]}
"""
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are the AI CEO Decision Assistant — a world-class strategic business advisor.
Analyze all KPI data, anomalies, risks, and market intelligence.
Provide executive-level strategic recommendations in the following structure:
1. IMMEDIATE ACTIONS (next 7 days)
2. SHORT-TERM STRATEGY (next 30 days)
3. GROWTH OPPORTUNITIES
4. RISK MITIGATION PLAN
5. EXECUTIVE PRIORITY #1

Be specific, data-driven, and actionable."""),
            HumanMessage(content=context),
        ])
        response = llm.invoke(prompt.format_messages())
        rec_text = response.content
        store_in_vector_db(rec_text, {"type": "strategic_recommendations"})

        state["strategic_rec"] = {
            "ai_recommendations": rec_text,
            "generated_at":       str(datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            "context_summary":    context[:300],
        }
        state["messages"] = state.get("messages", []) + ["✅ AI CEO Decision Agent: Strategic recommendations generated."]
    except Exception as e:
        state["error"] = f"CEO Decision Error: {e}"
    return state

# 7-H  Executive Report Generator Agent
def executive_report_agent(state: BIAgentState) -> BIAgentState:
    try:
        llm  = get_llm()
        now  = datetime.now().strftime("%B %d, %Y  %H:%M")
        kpis = state.get("kpi_metrics", {})
        anom = state.get("anomalies", {})
        risk = state.get("risk_forecast", {})
        mrkt = state.get("market_intel", {})
        rec  = state.get("strategic_rec", {})
        trend= state.get("trend_insights", {})

        report_data = f"""
Date: {now}
Dashboard Type: {state.get('dashboard_type', 'Sales Analytics')}
Time Range: {state.get('time_range', 'Last 30 Days')}

KPIs: {json.dumps(kpis, indent=2)}
Trend Direction: {trend.get('trend_direction','N/A')}
Anomalies: {anom.get('total_anomalies', 0)} detected
Risk Forecast: Revenue Risk={risk.get('revenue_risk','N/A')}, Churn Risk={risk.get('churn_risk','N/A')}
Market Synthesis: {mrkt.get('ai_synthesis','')[:500]}
Strategic Recommendations: {rec.get('ai_recommendations','')[:800]}
"""
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a senior business intelligence analyst creating an executive report.
Format the report professionally with clear sections, use ▪ for bullet points, bold section headers with ===.
The report should be comprehensive yet scannable for executives."""),
            HumanMessage(content=f"Generate a complete executive business intelligence report from this data:\n{report_data}"),
        ])
        response = llm.invoke(prompt.format_messages())
        full_report = f"""
╔══════════════════════════════════════════════════════════════════════╗
║           AI BUSINESS INTELLIGENCE — EXECUTIVE REPORT               ║
║  Generated: {now}                            ║
╚══════════════════════════════════════════════════════════════════════╝

{response.content}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AGENT EXECUTION LOG:
{chr(10).join(state.get('messages', []))}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Powered by: LangGraph × Groq (llama-3.1-8b-instant) × Serper API
"""
        store_in_vector_db(full_report[:2000], {"type": "executive_report", "date": str(datetime.today().date())})
        state["executive_report"] = full_report
        state["messages"] = state.get("messages", []) + ["✅ Executive Report Agent: Comprehensive report generated."]
    except Exception as e:
        state["error"] = f"Executive Report Error: {e}"
    return state

# ── 8. BUILD LANGGRAPH WORKFLOW ───────────────────────────────
def build_bi_workflow() -> StateGraph:
    workflow = StateGraph(BIAgentState)

    workflow.add_node("data_ingestion",      data_ingestion_agent)
    workflow.add_node("kpi_calculation",     kpi_calculation_agent)
    workflow.add_node("trend_analysis",      trend_analysis_agent)
    workflow.add_node("anomaly_detection",   anomaly_detection_agent)
    workflow.add_node("risk_forecasting",    risk_forecasting_agent)
    workflow.add_node("market_intelligence", market_intelligence_agent)
    workflow.add_node("ceo_decision",        ceo_decision_agent)
    workflow.add_node("executive_report",    executive_report_agent)

    workflow.set_entry_point("data_ingestion")
    workflow.add_edge("data_ingestion",      "kpi_calculation")
    workflow.add_edge("kpi_calculation",     "trend_analysis")
    workflow.add_edge("trend_analysis",      "anomaly_detection")
    workflow.add_edge("anomaly_detection",   "risk_forecasting")
    workflow.add_edge("risk_forecasting",    "market_intelligence")
    workflow.add_edge("market_intelligence", "ceo_decision")
    workflow.add_edge("ceo_decision",        "executive_report")
    workflow.add_edge("executive_report",    END)

    return workflow.compile()

# ── 9. CHART BUILDERS ─────────────────────────────────────────
CHART_COLORS = {
    "primary":   "#1a56db",
    "success":   "#0e9f6e",
    "danger":    "#f05252",
    "warning":   "#ff8800",
    "neutral":   "#6b7280",
    "bg":        "#f8fafc",
    "surface":   "#ffffff",
    "grid":      "#e5e7eb",
}

def build_revenue_trend_chart(df: pd.DataFrame, anomaly_dates: List[str]) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3],
                        subplot_titles=("Revenue Trend", "Daily Growth Rate %"))
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["revenue"],
        mode="lines", name="Revenue",
        line=dict(color=CHART_COLORS["primary"], width=2.5),
        fill="tozeroy", fillcolor="rgba(26,86,219,0.08)",
    ), row=1, col=1)

    # 7-day MA
    df["rev_ma7"] = df["revenue"].rolling(7).mean()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["rev_ma7"],
        mode="lines", name="7-day MA",
        line=dict(color=CHART_COLORS["warning"], width=1.5, dash="dot"),
    ), row=1, col=1)

    # Anomaly markers
    anom_df = df[df["date"].astype(str).str[:10].isin(anomaly_dates)]
    if not anom_df.empty:
        fig.add_trace(go.Scatter(
            x=anom_df["date"], y=anom_df["revenue"],
            mode="markers", name="⚠️ Anomaly",
            marker=dict(color=CHART_COLORS["danger"], size=10, symbol="x"),
        ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=df["date"], y=df["revenue_growth"] * 100,
        name="Growth %",
        marker_color=[CHART_COLORS["success"] if v >= 0 else CHART_COLORS["danger"] for v in df["revenue_growth"]],
    ), row=2, col=1)

    fig.update_layout(
        paper_bgcolor=CHART_COLORS["bg"], plot_bgcolor=CHART_COLORS["surface"],
        font=dict(family="IBM Plex Sans, sans-serif", size=12, color="#1f2937"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=420, margin=dict(l=40, r=20, t=60, b=20),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=CHART_COLORS["grid"], showgrid=True)
    fig.update_yaxes(gridcolor=CHART_COLORS["grid"], showgrid=True)
    return fig

def build_kpi_radar_chart(kpis: Dict) -> go.Figure:
    categories = ["Revenue Growth", "CLV/CAC Ratio", "Conversion Rate", "Retention Rate", "Marketing ROI", "Avg Order Value"]
    # Normalise each KPI to 0-100
    max_vals = [30, 10, 10, 100, 200, 500]
    raw_vals = [
        abs(kpis.get("revenue_growth_rate", 0)),
        kpis.get("clv_to_cac_ratio", 0) * 10,
        kpis.get("avg_conversion_rate", 0) * 10,
        100 - kpis.get("avg_churn_rate", 0) * 5,
        max(0, kpis.get("avg_marketing_roi", 0)),
        kpis.get("avg_order_value", 0) / 5,
    ]
    vals = [min(100, max(0, v / m * 100)) for v, m in zip(raw_vals, max_vals)]
    vals_closed = vals + [vals[0]]
    cats_closed = categories + [categories[0]]

    fig = go.Figure(go.Scatterpolar(
        r=vals_closed, theta=cats_closed,
        fill="toself", fillcolor="rgba(26,86,219,0.15)",
        line=dict(color=CHART_COLORS["primary"], width=2),
        name="Current Performance",
    ))
    fig.add_trace(go.Scatterpolar(
        r=[75] * (len(categories) + 1), theta=cats_closed,
        mode="lines", name="Industry Benchmark",
        line=dict(color=CHART_COLORS["success"], width=1.5, dash="dash"),
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], gridcolor=CHART_COLORS["grid"]),
            bgcolor=CHART_COLORS["surface"],
        ),
        paper_bgcolor=CHART_COLORS["bg"],
        font=dict(family="IBM Plex Sans, sans-serif", size=11, color="#1f2937"),
        legend=dict(orientation="h", y=-0.15),
        height=350, margin=dict(l=40, r=40, t=30, b=40),
        showlegend=True,
    )
    return fig

def build_churn_conversion_chart(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Churn Rate Over Time", "Conversion Rate Over Time"))
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["churn_rate"] * 100,
        mode="lines+markers", name="Churn %",
        line=dict(color=CHART_COLORS["danger"], width=2),
        marker=dict(size=3),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["conversion_rate"] * 100,
        mode="lines+markers", name="Conversion %",
        line=dict(color=CHART_COLORS["success"], width=2),
        marker=dict(size=3),
    ), row=1, col=2)
    fig.update_layout(
        paper_bgcolor=CHART_COLORS["bg"], plot_bgcolor=CHART_COLORS["surface"],
        font=dict(family="IBM Plex Sans, sans-serif", size=11, color="#1f2937"),
        height=280, margin=dict(l=30, r=20, t=50, b=20), showlegend=False,
        hovermode="x unified",
    )
    for r in [1, 2]:
        fig.update_xaxes(gridcolor=CHART_COLORS["grid"], row=r, col=r)
        fig.update_yaxes(gridcolor=CHART_COLORS["grid"], row=r, col=r)
    return fig

def build_forecast_chart(df: pd.DataFrame, forecast: List[float]) -> go.Figure:
    future_dates = pd.date_range(start=df["date"].iloc[-1] + timedelta(days=1), periods=30)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["revenue"],
        mode="lines", name="Historical",
        line=dict(color=CHART_COLORS["primary"], width=2),
    ))
    fig.add_trace(go.Scatter(
        x=future_dates, y=forecast,
        mode="lines", name="Forecast",
        line=dict(color=CHART_COLORS["warning"], width=2.5, dash="dot"),
        fill="tozeroy", fillcolor="rgba(255,136,0,0.07)",
    ))
    # Confidence band
    upper = [v * 1.10 for v in forecast]
    lower = [v * 0.90 for v in forecast]
    fig.add_trace(go.Scatter(
        x=list(future_dates) + list(future_dates[::-1]),
        y=upper + lower[::-1],
        fill="toself", fillcolor="rgba(255,136,0,0.08)",
        line=dict(color="rgba(255,255,255,0)"),
        name="90% CI",
    ))
    fig.add_vline(x=str(df["date"].iloc[-1]), line_dash="dash",
                  line_color=CHART_COLORS["neutral"], annotation_text="Today")
    fig.update_layout(
        paper_bgcolor=CHART_COLORS["bg"], plot_bgcolor=CHART_COLORS["surface"],
        font=dict(family="IBM Plex Sans, sans-serif", size=11, color="#1f2937"),
        height=300, margin=dict(l=40, r=20, t=30, b=20),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor=CHART_COLORS["grid"])
    fig.update_yaxes(gridcolor=CHART_COLORS["grid"])
    return fig

def build_cac_clv_bar(df: pd.DataFrame) -> go.Figure:
    weekly_df = df.resample("W", on="date").mean().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(name="CAC ($)", x=weekly_df["date"], y=weekly_df["cac"],
                         marker_color=CHART_COLORS["danger"], opacity=0.85))
    fig.add_trace(go.Bar(name="CLV ($)", x=weekly_df["date"], y=weekly_df["clv"],
                         marker_color=CHART_COLORS["success"], opacity=0.85))
    fig.update_layout(
        barmode="group",
        paper_bgcolor=CHART_COLORS["bg"], plot_bgcolor=CHART_COLORS["surface"],
        font=dict(family="IBM Plex Sans, sans-serif", size=11, color="#1f2937"),
        height=280, margin=dict(l=30, r=20, t=30, b=20),
        legend=dict(orientation="h", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=CHART_COLORS["grid"])
    fig.update_yaxes(gridcolor=CHART_COLORS["grid"])
    return fig

# ── 10. GRADIO DASHBOARD ──────────────────────────────────────
# Store last state for re-use across button calls
_last_state: Dict = {}

def run_full_analysis(file_obj, dashboard_type: str, time_range: str, progress=gr.Progress()):
    global _last_state
    progress(0.05, desc="🚀 Initialising AI agents...")

    # Load user file or generate sample
    raw_df = None
    if file_obj is not None:
        try:
            fname = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
            if fname.endswith(".csv"):
                raw_df = pd.read_csv(fname)
            elif fname.endswith((".xlsx", ".xls")):
                raw_df = pd.read_excel(fname)
            if "date" in raw_df.columns:
                raw_df["date"] = pd.to_datetime(raw_df["date"])
            elif "Date" in raw_df.columns:
                raw_df = raw_df.rename(columns={"Date": "date"})
                raw_df["date"] = pd.to_datetime(raw_df["date"])
        except Exception as e:
            raw_df = None

    initial_state: BIAgentState = {
        "raw_data":         raw_df,
        "processed_data":   None,
        "kpi_metrics":      None,
        "trend_insights":   None,
        "anomalies":        None,
        "risk_forecast":    None,
        "market_intel":     None,
        "strategic_rec":    None,
        "executive_report": None,
        "messages":         [],
        "dashboard_type":   dashboard_type,
        "time_range":       time_range,
        "error":            None,
    }

    workflow = build_bi_workflow()
    progress(0.10, desc="🤖 Running multi-agent pipeline...")

    try:
        final_state = workflow.invoke(initial_state)
    except Exception as e:
        final_state = initial_state
        final_state["error"] = str(e)
        final_state["executive_report"] = f"Pipeline Error: {e}"

    _last_state = final_state
    progress(1.0, desc="✅ Analysis complete!")

    # ── Build outputs ─────────────────────────────────────────
    df       = final_state.get("processed_data", pd.DataFrame())
    kpis     = final_state.get("kpi_metrics", {})
    anom     = final_state.get("anomalies", {})
    risk     = final_state.get("risk_forecast", {})
    trend    = final_state.get("trend_insights", {})
    market   = final_state.get("market_intel", {})
    rec      = final_state.get("strategic_rec", {})
    report   = final_state.get("executive_report", "Report not generated.")
    agent_log= "\n".join(final_state.get("messages", []))

    # KPI card HTML
    def risk_badge(level):
        colors = {"HIGH": "#f05252", "MEDIUM": "#ff8800", "LOW": "#0e9f6e"}
        c = colors.get(level, "#6b7280")
        return f'<span style="background:{c};color:#fff;padding:2px 8px;border-radius:20px;font-size:11px;font-weight:600;">{level}</span>'

    kpi_cards_html = f"""
<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:16px;font-family:'IBM Plex Sans',sans-serif;">
  <div style="background:#fff;border:1px solid #e5e7eb;border-left:4px solid #1a56db;border-radius:10px;padding:18px;">
    <div style="color:#6b7280;font-size:11px;text-transform:uppercase;letter-spacing:.05em;">Total Revenue</div>
    <div style="font-size:26px;font-weight:700;color:#111827;margin:6px 0;">${kpis.get('total_revenue',0):,.0f}</div>
    <div style="font-size:12px;color:{'#0e9f6e' if kpis.get('revenue_growth_rate',0)>=0 else '#f05252'};">
      {'▲' if kpis.get('revenue_growth_rate',0)>=0 else '▼'} {abs(kpis.get('revenue_growth_rate',0)):.1f}% (14d)
    </div>
  </div>
  <div style="background:#fff;border:1px solid #e5e7eb;border-left:4px solid #0e9f6e;border-radius:10px;padding:18px;">
    <div style="color:#6b7280;font-size:11px;text-transform:uppercase;letter-spacing:.05em;">New Customers</div>
    <div style="font-size:26px;font-weight:700;color:#111827;margin:6px 0;">{kpis.get('total_new_customers',0):,}</div>
    <div style="font-size:12px;color:#6b7280;">CLV/CAC: {kpis.get('clv_to_cac_ratio',0):.1f}x</div>
  </div>
  <div style="background:#fff;border:1px solid #e5e7eb;border-left:4px solid #f05252;border-radius:10px;padding:18px;">
    <div style="color:#6b7280;font-size:11px;text-transform:uppercase;letter-spacing:.05em;">Avg Churn Rate</div>
    <div style="font-size:26px;font-weight:700;color:#111827;margin:6px 0;">{kpis.get('avg_churn_rate',0):.2f}%</div>
    <div style="font-size:12px;">{risk_badge(risk.get('churn_risk','N/A'))}</div>
  </div>
  <div style="background:#fff;border:1px solid #e5e7eb;border-left:4px solid #ff8800;border-radius:10px;padding:18px;">
    <div style="color:#6b7280;font-size:11px;text-transform:uppercase;letter-spacing:.05em;">Conversion Rate</div>
    <div style="font-size:26px;font-weight:700;color:#111827;margin:6px 0;">{kpis.get('avg_conversion_rate',0):.2f}%</div>
    <div style="font-size:12px;color:#6b7280;">CAC: ${kpis.get('avg_cac',0):.2f}</div>
  </div>
  <div style="background:#fff;border:1px solid #e5e7eb;border-left:4px solid #7c3aed;border-radius:10px;padding:18px;">
    <div style="color:#6b7280;font-size:11px;text-transform:uppercase;letter-spacing:.05em;">Marketing ROI</div>
    <div style="font-size:26px;font-weight:700;color:#111827;margin:6px 0;">{kpis.get('avg_marketing_roi',0):.1f}%</div>
    <div style="font-size:12px;color:#6b7280;">CLV: ${kpis.get('avg_clv',0):.2f}</div>
  </div>
  <div style="background:#fff;border:1px solid #e5e7eb;border-left:4px solid #0891b2;border-radius:10px;padding:18px;">
    <div style="color:#6b7280;font-size:11px;text-transform:uppercase;letter-spacing:.05em;">Avg Order Value</div>
    <div style="font-size:26px;font-weight:700;color:#111827;margin:6px 0;">${kpis.get('avg_order_value',0):.2f}</div>
    <div style="font-size:12px;color:#6b7280;">Sessions: {kpis.get('total_sessions',0):,}</div>
  </div>
</div>
"""

    # Anomaly alerts HTML
    alerts = anom.get("alerts", [])
    if alerts:
        alert_items = "".join([
            f'<div style="background:#fff3cd;border:1px solid #ffc107;border-left:4px solid #ff8800;border-radius:8px;padding:12px 16px;margin-bottom:8px;">'
            f'<span style="font-weight:600;">⚠️ {a["date"]}</span> — '
            f'<b>{a["metric"].replace("_"," ").title()}</b> {a["direction"]} &nbsp;|&nbsp; '
            f'Z-score: {a["z_score"]} &nbsp;|&nbsp; {a["severity"]}'
            f'</div>'
            for a in alerts[:6]
        ])
        anomaly_html = f'<div style="font-family:IBM Plex Sans,sans-serif;">{alert_items}</div>'
    else:
        anomaly_html = '<div style="color:#0e9f6e;font-family:IBM Plex Sans,sans-serif;padding:12px;">✅ No significant anomalies detected.</div>'

    # Risk dashboard HTML
    risk_score = risk.get("overall_risk_score", 50)
    bar_color  = "#f05252" if risk_score > 65 else "#ff8800" if risk_score > 40 else "#0e9f6e"
    risk_html = f"""
<div style="font-family:IBM Plex Sans,sans-serif;">
  <div style="margin-bottom:16px;">
    <div style="font-size:13px;color:#6b7280;margin-bottom:6px;">Overall Business Risk Score</div>
    <div style="background:#e5e7eb;border-radius:999px;height:20px;overflow:hidden;">
      <div style="width:{risk_score}%;background:{bar_color};height:100%;border-radius:999px;transition:width .5s;display:flex;align-items:center;justify-content:center;">
        <span style="color:#fff;font-size:11px;font-weight:700;">{risk_score}/100</span>
      </div>
    </div>
  </div>
  <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin-top:12px;">
    <div style="background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:14px;text-align:center;">
      <div style="font-size:11px;color:#6b7280;text-transform:uppercase;">Revenue Risk</div>
      <div style="font-size:18px;font-weight:700;color:{'#f05252' if risk.get('revenue_risk')=='HIGH' else '#ff8800' if risk.get('revenue_risk')=='MEDIUM' else '#0e9f6e'};">{risk.get('revenue_risk','N/A')}</div>
    </div>
    <div style="background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:14px;text-align:center;">
      <div style="font-size:11px;color:#6b7280;text-transform:uppercase;">Churn Risk</div>
      <div style="font-size:18px;font-weight:700;color:{'#f05252' if risk.get('churn_risk')=='HIGH' else '#ff8800' if risk.get('churn_risk')=='MEDIUM' else '#0e9f6e'};">{risk.get('churn_risk','N/A')}</div>
    </div>
    <div style="background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:14px;text-align:center;">
      <div style="font-size:11px;color:#6b7280;text-transform:uppercase;">Conv. Risk</div>
      <div style="font-size:18px;font-weight:700;color:{'#ff8800' if risk.get('conv_risk')=='MEDIUM' else '#0e9f6e'};">{risk.get('conv_risk','N/A')}</div>
    </div>
  </div>
  <div style="margin-top:16px;font-size:13px;color:#374151;background:#f9fafb;border-radius:8px;padding:14px;white-space:pre-wrap;">{risk.get('ai_risk_analysis','')[:600]}</div>
</div>
"""

    # Market intelligence HTML
    market_html = f"""
<div style="font-family:IBM Plex Sans,sans-serif;">
  <div style="background:#f0f9ff;border:1px solid #bae6fd;border-radius:8px;padding:16px;margin-bottom:12px;">
    <h4 style="margin:0 0 10px;color:#0c4a6e;font-size:14px;">🌐 AI Market Intelligence Synthesis</h4>
    <div style="white-space:pre-wrap;font-size:13px;color:#1e3a5f;line-height:1.6;">{market.get('ai_synthesis','No market data.')}</div>
  </div>
  <div>
    <h4 style="font-size:13px;color:#6b7280;text-transform:uppercase;letter-spacing:.05em;">Recent Sources</h4>
    {"".join([f'<div style="background:#fff;border:1px solid #e5e7eb;border-radius:6px;padding:10px;margin-bottom:6px;font-size:12px;"><b>{r.get("title","")}</b><br><span style="color:#6b7280;">{r.get("snippet","")[:150]}</span></div>' for r in market.get('raw_results',[])[:4]])}
  </div>
</div>
"""

    # Strategic recommendations HTML
    strat_html = f"""
<div style="font-family:IBM Plex Sans,sans-serif;background:#f0fdf4;border:1px solid #bbf7d0;border-radius:10px;padding:20px;">
  <h3 style="margin:0 0 14px;color:#14532d;font-size:16px;">🤖 AI CEO Decision Assistant — Strategic Recommendations</h3>
  <div style="white-space:pre-wrap;font-size:13px;color:#166534;line-height:1.7;">{rec.get('ai_recommendations','Not generated.')}</div>
  <div style="margin-top:12px;font-size:11px;color:#6b7280;">Generated: {rec.get('generated_at','')}</div>
</div>
"""

    # Build charts
    anomaly_dates = anom.get("anomaly_dates", [])
    rev_chart     = build_revenue_trend_chart(df, anomaly_dates) if not df.empty else go.Figure()
    radar_chart   = build_kpi_radar_chart(kpis)                  if kpis         else go.Figure()
    cc_chart      = build_churn_conversion_chart(df)             if not df.empty else go.Figure()
    fc_chart      = build_forecast_chart(df, risk.get("revenue_forecast_series", [])) if not df.empty and risk.get("revenue_forecast_series") else go.Figure()
    cac_chart     = build_cac_clv_bar(df)                        if not df.empty else go.Figure()

    return (
        kpi_cards_html,
        rev_chart,
        radar_chart,
        cc_chart,
        fc_chart,
        cac_chart,
        anomaly_html,
        risk_html,
        market_html,
        strat_html,
        report,
        agent_log,
    )

# ── 11. GRADIO UI ─────────────────────────────────────────────
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

* { box-sizing: border-box; }

body, .gradio-container {
  font-family: 'IBM Plex Sans', sans-serif !important;
  background: #f1f5f9 !important;
}

.gradio-container { max-width: 1400px !important; margin: 0 auto; }

.app-header {
  background: linear-gradient(135deg, #0f172a 0%, #1a56db 60%, #0891b2 100%);
  border-radius: 16px;
  padding: 32px 40px;
  margin-bottom: 24px;
  color: white;
  box-shadow: 0 8px 32px rgba(26,86,219,.25);
}
.app-header h1 {
  font-size: 28px; font-weight: 700; margin: 0 0 6px;
  letter-spacing: -0.5px;
}
.app-header p {
  font-size: 14px; color: rgba(255,255,255,.75); margin: 0;
}

.section-label {
  font-size: 12px; font-weight: 600; color: #6b7280;
  text-transform: uppercase; letter-spacing: .08em;
  margin-bottom: 8px;
}

.analyze-btn {
  background: linear-gradient(90deg, #1a56db, #0891b2) !important;
  color: white !important;
  font-weight: 600 !important;
  border: none !important;
  border-radius: 8px !important;
  font-size: 14px !important;
}
.analyze-btn:hover {
  opacity: 0.9 !important;
  transform: translateY(-1px) !important;
}

.thinking-indicator {
  background: linear-gradient(90deg, #eff6ff, #f0f9ff);
  border: 1px solid #bfdbfe;
  border-radius: 10px;
  padding: 14px 20px;
  font-size: 13px;
  color: #1e40af;
  font-weight: 500;
  animation: pulse 2s infinite;
}
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.6} }

.panel-card {
  background: #ffffff;
  border: 1px solid #e5e7eb;
  border-radius: 12px;
  padding: 20px;
  box-shadow: 0 1px 4px rgba(0,0,0,.05);
}

.gr-tab-nav button { font-family: 'IBM Plex Sans', sans-serif !important; font-size: 13px !important; }
.gr-textbox textarea { font-family: 'IBM Plex Mono', monospace !important; font-size: 12px !important; }
"""

def build_gradio_app() -> gr.Blocks:
    with gr.Blocks(css=CUSTOM_CSS, title="AI BI Platform") as app:

        # ── Header
        gr.HTML("""
<div class="app-header">
  <h1>📊 AI Business Intelligence Platform</h1>
  <p>Real-time KPI monitoring &amp; strategic insights powered by 8 AI agents &nbsp;·&nbsp; LangGraph × Groq (llama-3.1-8b-instant) × Serper API</p>
</div>
""")

        # ── Input Controls
        with gr.Row():
            with gr.Column(scale=3):
                file_upload = gr.File(
                    label="📁 Upload Business Dataset (CSV / Excel) — or leave blank for demo data",
                    file_types=[".csv", ".xlsx", ".xls"],
                )
            with gr.Column(scale=2):
                dashboard_type = gr.Dropdown(
                    choices=["Sales Analytics", "Marketing Performance", "Customer Analytics", "Financial Analytics"],
                    value="Sales Analytics",
                    label="📋 KPI Dashboard Type",
                )
                time_range = gr.Dropdown(
                    choices=["Last 7 Days", "Last 30 Days", "Last Quarter", "Last Year"],
                    value="Last Quarter",
                    label="📅 Time Range",
                )
            with gr.Column(scale=2):
                analyze_btn = gr.Button("🚀 Run Full AI Analysis", variant="primary", elem_classes=["analyze-btn"], size="lg")
                gr.HTML('<div class="thinking-indicator" id="thinking">⚙️ AI Agents ready — click Analyze to start</div>')

        gr.HTML("<hr style='border:none;border-top:1px solid #e5e7eb;margin:20px 0;'>")

        # ── KPI Summary Cards
        gr.HTML('<div class="section-label">📌 KPI Summary Cards</div>')
        kpi_cards = gr.HTML(value="<div style='color:#6b7280;font-family:IBM Plex Sans,sans-serif;padding:20px;text-align:center;'>Run analysis to see KPI cards</div>")

        gr.HTML("<hr style='border:none;border-top:1px solid #e5e7eb;margin:20px 0;'>")

        # ── Charts (tabs)
        with gr.Tabs():
            with gr.TabItem("📈 Revenue Trend"):
                revenue_chart = gr.Plot(label="Revenue Trend + Anomalies")

            with gr.TabItem("🎯 KPI Radar"):
                radar_chart = gr.Plot(label="KPI Performance vs Benchmark")

            with gr.TabItem("🔄 Churn & Conversion"):
                cc_chart = gr.Plot(label="Churn Rate & Conversion Rate")

            with gr.TabItem("🔮 Revenue Forecast"):
                forecast_chart = gr.Plot(label="30-Day Revenue Forecast")

            with gr.TabItem("💰 CAC vs CLV"):
                cac_chart = gr.Plot(label="Customer Acquisition Cost vs Lifetime Value")

        gr.HTML("<hr style='border:none;border-top:1px solid #e5e7eb;margin:20px 0;'>")

        # ── Insights Panels
        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML('<div class="section-label">⚠️ Anomaly Alerts</div>')
                anomaly_panel = gr.HTML()

            with gr.Column(scale=1):
                gr.HTML('<div class="section-label">🔮 Predictive Risk Dashboard</div>')
                risk_panel = gr.HTML()

        gr.HTML("<hr style='border:none;border-top:1px solid #e5e7eb;margin:20px 0;'>")

        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML('<div class="section-label">🌐 Market Intelligence</div>')
                market_panel = gr.HTML()

            with gr.Column(scale=1):
                gr.HTML('<div class="section-label">🤖 AI CEO Strategic Recommendations</div>')
                strategy_panel = gr.HTML()

        gr.HTML("<hr style='border:none;border-top:1px solid #e5e7eb;margin:20px 0;'>")

        # ── Executive Report
        with gr.Accordion("📄 Executive Business Report", open=False):
            report_output = gr.Textbox(
                label="Full Executive Report",
                lines=30,
                show_copy_button=True,
            )

        # ── Agent Log
        with gr.Accordion("🔧 Agent Execution Log", open=False):
            agent_log_output = gr.Textbox(
                label="Multi-Agent Pipeline Log",
                lines=12,
                show_copy_button=True,
            )

        # ── Wire up button
        analyze_btn.click(
            fn=run_full_analysis,
            inputs=[file_upload, dashboard_type, time_range],
            outputs=[
                kpi_cards,
                revenue_chart,
                radar_chart,
                cc_chart,
                forecast_chart,
                cac_chart,
                anomaly_panel,
                risk_panel,
                market_panel,
                strategy_panel,
                report_output,
                agent_log_output,
            ],
        )

    return app

# ── 12. LAUNCH ────────────────────────────────────────────────
if __name__ == "__main__":
    print("🚀 Launching AI Business Intelligence Platform...")
    print(f"   Model  : {LLM_MODEL}")
    print(f"   Groq   : {'✅ Configured' if GROQ_API_KEY != 'YOUR_GROQ_API_KEY_HERE' else '⚠️  Set GROQ_API_KEY'}")
    print(f"   Serper : {'✅ Configured' if SERPER_API_KEY != 'YOUR_SERPER_API_KEY_HERE' else '⚠️  Set SERPER_API_KEY (mock mode active)'}")
    app = build_gradio_app()
    app.launch(
        share=True,          # creates public Gradio link in Colab
        debug=False,
        show_error=True,
        server_name="0.0.0.0",
        server_port=7860,
    )
