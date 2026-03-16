# 📊 AI Business Intelligence & KPI Monitoring Platform

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-FF6B6B?style=for-the-badge)
![Groq](https://img.shields.io/badge/Groq-llama--3.1--8b-F54F29?style=for-the-badge)
![Gradio](https://img.shields.io/badge/Gradio-Dashboard-FF7C00?style=for-the-badge&logo=gradio)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)

**An Agentic AI-powered Business Intelligence platform that monitors KPIs, detects anomalies, forecasts risks, and generates executive-level strategic insights — powered by 8 collaborative AI agents.**

[🚀 Open in Colab](#-run-in-google-colab) · [📸 Screenshots](#-dashboard-preview) · [🏗️ Architecture](#-architecture) · [⚙️ Setup](#-setup)

</div>

---

## ✨ Features

| Feature | Description |
|---|---|
| 📥 **Data Ingestion** | Upload CSV/Excel or auto-generate realistic demo data |
| 📐 **KPI Calculation** | 15+ business metrics: revenue growth, CAC, CLV, churn, conversion, ROI |
| 📈 **Trend Analysis** | Linear regression on KPI time-series with AI narrative insights |
| 🚨 **Anomaly Detection** | Isolation Forest ML model flags unusual KPI patterns with Z-scores |
| 🔮 **Risk Forecasting** | 30-day predictive KPI forecasts with confidence intervals |
| 🌐 **Market Intelligence** | Serper API web search → AI-synthesized competitor & industry signals |
| 🤖 **AI CEO Advisor** | Executive strategic recommendations across 5 business dimensions |
| 📄 **Executive Report** | Board-ready business intelligence report, auto-stored in FAISS vector DB |

---

## 🏗️ Architecture

```
Business Data Input (CSV / Excel / Auto-generated)
           │
           ▼
┌─────────────────────┐
│  Agent 1            │  Data Ingestion — clean, preprocess, structure
│  Data Ingestion     │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Agent 2            │  KPI Calculation — 15 business metrics
│  KPI Calculator     │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Agent 3            │  Trend Analysis — slope, R², AI insights (Groq)
│  Trend Analyst      │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Agent 4            │  Anomaly Detection — Isolation Forest ML
│  Anomaly Detector   │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Agent 5            │  Risk Forecasting — 30-day linear forecast
│  Risk Forecaster    │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Agent 6            │  Market Intelligence — Serper API + LLM synthesis
│  Market Analyst     │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Agent 7            │  AI CEO Decision Assistant — strategic playbook
│  CEO Advisor        │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Agent 8            │  Executive Report Generator → FAISS Vector DB
│  Report Generator   │
└──────────┬──────────┘
           ▼
   Gradio Dashboard UI
```

**Tech Stack:**
- 🧠 **LLM:** Groq API — `llama-3.1-8b-instant`
- 🔗 **Agent Orchestration:** LangGraph (`StateGraph`)
- 🌐 **Web Search:** Serper API
- 🗄️ **Vector Store:** FAISS (LangChain)
- 📊 **Charts:** Plotly
- 🖥️ **UI:** Gradio 4.x
- 🤖 **ML:** scikit-learn (IsolationForest, LinearRegression)

---

## 🚀 Run in Google Colab

The fastest way to run this project:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/ai-bi-kpi-platform/blob/main/AI_BI_Platform.ipynb)

> ⚠️ Replace `YOUR_USERNAME` with your GitHub username after uploading.

**Steps:**
1. Click the badge above to open in Colab
2. Set your API keys in **Cell 3**
3. Run all cells top-to-bottom (`Runtime → Run all`)
4. Click the Gradio public share link that appears

---

## ⚙️ Setup

### Prerequisites

- Python 3.10+
- [Groq API Key](https://console.groq.com/keys) (free)
- [Serper API Key](https://serper.dev) (free tier — optional, mock mode works without it)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/ai-bi-kpi-platform.git
cd ai-bi-kpi-platform

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set environment variables
cp .env.example .env
# Edit .env and add your API keys

# 5. Run the platform
python ai_bi_platform.py
```

### Environment Variables

Create a `.env` file in the project root (copy from `.env.example`):

```env
GROQ_API_KEY=your_groq_api_key_here
SERPER_API_KEY=your_serper_api_key_here   # Optional
```

---

## 📊 Dashboard Preview

### KPI Summary Cards
Six real-time metric cards showing Revenue, New Customers, Churn Rate, Conversion Rate, Marketing ROI, and Average Order Value — each with trend indicators and risk badges.

### Interactive Charts
| Chart | Description |
|---|---|
| 📈 Revenue Trend | Daily revenue + 7-day MA + anomaly markers + growth rate bars |
| 🎯 KPI Radar | Hexagonal performance chart vs industry benchmark |
| 🔄 Churn & Conversion | Side-by-side trend lines |
| 🔮 Revenue Forecast | 30-day projection with 90% confidence interval |
| 💰 CAC vs CLV | Weekly grouped bar chart |

### AI Insight Panels
- ⚠️ Anomaly Alerts with severity scores
- 🔮 Predictive Risk Dashboard (revenue / churn / conversion)
- 🌐 Market Intelligence (competitor insights, industry trends)
- 🤖 CEO Strategic Recommendations (5-section playbook)
- 📄 Full Executive Report (copyable)

---

## 📂 Project Structure

```
ai-bi-kpi-platform/
├── 📓 AI_BI_Platform.ipynb      # Google Colab notebook (recommended)
├── 🐍 ai_bi_platform.py         # Standalone Python script
├── 📋 requirements.txt          # Python dependencies
├── 🔑 .env.example              # Environment variable template
├── 🚫 .gitignore                # Git ignore rules
├── 📄 LICENSE                   # MIT License
└── 📖 README.md                 # This file
```

---

## 🧑‍💼 Example KPIs Monitored

- **Revenue Growth Rate** — 14-day period-over-period
- **Customer Acquisition Cost (CAC)**
- **Customer Lifetime Value (CLV)** & CLV/CAC Ratio
- **Customer Churn Rate** — daily with trend
- **Conversion Rate** — sessions → customers
- **Marketing ROI** — (revenue − spend) / spend
- **Average Order Value**
- **Bounce Rate & Sessions**

---

## 🎯 Industry Use Cases

| Industry | Use Case |
|---|---|
| 🏢 Corporate Strategy | Monitor company-wide KPIs and board reporting |
| 📣 Marketing Teams | Track campaign effectiveness and ROI |
| 🛒 E-commerce | Sales performance, cart abandonment, CLV |
| 💻 SaaS Companies | Churn prediction, MRR tracking, retention |
| 🏦 Finance | Revenue forecasting, risk assessment |

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📜 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.

---

## 🙏 Acknowledgements

- [LangGraph](https://github.com/langchain-ai/langgraph) — Multi-agent orchestration
- [Groq](https://groq.com) — Ultra-fast LLM inference
- [Serper.dev](https://serper.dev) — Google Search API
- [Gradio](https://gradio.app) — Interactive ML UI
- [Plotly](https://plotly.com) — Interactive charts

---

<div align="center">
Built with ❤️ using LangGraph · Groq · Serper · Gradio
</div>
