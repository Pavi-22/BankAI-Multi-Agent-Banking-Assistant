# BankAI – Explainable Multi-Agent Banking Assistant

**An AI-powered banking assistant built using Python, Streamlit, Google Gemini and a modular multi-agent architecture.**

BankAI demonstrates how specialised AI agents can collaborate to handle banking-related queries through a central Supervisor Agent. It combines natural-language interaction, simulated banking tools and an explainable execution pipeline to make every interaction transparent and understandable.

## 🎥 Project Demo

**[Watch the BankAI Demo on Loom](https://www.loom.com/share/d134606e74934c3689314146d41860d0)**

## 🚀 Project Overview

BankAI explores a multi-agent approach to banking assistance. Instead of handling every task within a single component, the system distributes responsibilities across specialised agents coordinated by a Supervisor Agent.

**Key Highlights**
- Supervisor-based intent identification and routing.
- Three specialised banking agents.
- Natural-language interaction using Google Gemini.
- Simulated banking APIs and customer data.
- Explainable agent execution flow.
- Interactive Streamlit chatbot and banking dashboard.
- Modular LLM integration with a local fallback implementation.

## 🏗️ System Architecture

BankAI follows a Supervisor–Specialist multi-agent architecture.

```text
                  CUSTOMER QUERY
                        |
                        v
                 STREAMLIT CHAT UI
                        |
                        v
                 SUPERVISOR AGENT
                (Intent Identification
                     & Routing)
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
      BANKING       RISK/FRAUD    CREDIT/LOAN
       AGENT          AGENT         AGENT
          |             |             |
          v             v             v
     Banking Tools  Risk Tools   Credit Tools
          |             |             |
          +-------------+-------------+
                        |
                        v
               SIMULATED BANK DATA
                        |
                        v
                RESULT PROCESSING
                        |
                        v
                 GEMINI RESPONSE
                        |
                        v
                 CUSTOMER RESPONSE

           EXPLAINABLE EXECUTION TRACE
```

### Agent Responsibilities

| Agent | Responsibilities |
|---|---|
| Supervisor Agent | Identifies customer intent and routes requests to the appropriate specialised agent. |
| Banking Agent | Retrieves account balances and recent transaction history. |
| Risk/Fraud Agent | Detects suspicious transactions and explains declined payments. |
| Credit/Loan Agent | Evaluates indicative loan eligibility using sample customer financial information. |

### Query Processing Workflow

1. Customer submits a natural-language query.
2. Supervisor Agent identifies the relevant intent.
3. Query is routed to the appropriate specialised agent.
4. Agent invokes the required simulated banking tool.
5. Banking data is retrieved and processed.
6. Gemini generates a natural-language response.
7. The customer receives the result, with an execution trace available for inspection.

The application combines deterministic routing and banking logic with LLM-based language capabilities.

## 💡 Supported Banking Use Cases

| Use Case | Description | Agent |
|---|---|---|
| Account Balance | Retrieves balances across customer accounts. | Banking |
| Recent Transactions | Displays recent banking transactions. | Banking |
| Suspicious Transaction Detection | Identifies potentially suspicious transaction activity. | Risk/Fraud |
| Declined Payment Explanation | Explains declined transaction information and reasons. | Risk/Fraud |
| Loan Eligibility | Evaluates indicative loan eligibility using sample financial data. | Credit/Loan |

## ✨ Key Features

**Multi-Agent Coordination:** Specialised agents handle different banking responsibilities under a central Supervisor Agent.

**Natural-Language Interaction:** Google Gemini supports conversational response generation.

**Simulated Banking Operations:** Dedicated Python tools perform banking operations using structured sample customer data.

**Explainable Execution Flow:** Users can inspect intent identification, agent routing, tool execution and response processing.

**Interactive Interface:** Streamlit provides a chatbot and banking dashboard.

## 🛠️ Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM Integration | Google Gemini API |
| Agent Architecture | Supervisor and specialised agents |
| Banking Operations | Python-based simulated tools |
| Data Storage | JSON |
| Testing | Python unittest |
| Environment Configuration | python-dotenv |

## 📁 Project Structure

```text
BankAI/
├── agents/
│   ├── __init__.py
│   ├── supervisor_agent.py
│   ├── banking_agent.py
│   ├── risk_agent.py
│   └── credit_agent.py
│
├── data/
│   └── sample_bank_data.json
│
├── llm/
│   ├── __init__.py
│   └── client.py
│
├── tools/
│   ├── __init__.py
│   └── banking_tools.py
│
├── utils/
│   ├── __init__.py
│   └── trace.py
│
├── tests/
│   ├── __init__.py
│   └── test_bankai.py
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites
- Python 3.10 or later
- pip package manager
- Google Gemini API key

### 1. Clone the Repository

```bash
git clone https://github.com/Pavi-22/BankAI-Multi-Agent-Banking-Assistant.git

cd BankAI-Multi-Agent-Banking-Assistant
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a template.

```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Get your API key from [Google AI Studio](https://aistudio.google.com/apikey).

**Security:** Never upload your actual `.env` file or API key to GitHub.

### 4. Run the Application

```bash
streamlit run app.py
```

The application will launch in your browser.

### 5. Run Tests

```bash
python -m unittest discover -s tests -v
```

## 🧠 Engineering Approach

The project emphasises modularity, separation of responsibilities and explainability.

- **Modular Design:** Each specialised agent has a clearly defined responsibility.
- **Separation of Concerns:** Agent coordination, banking operations, LLM integration and execution tracing are maintained in separate modules.
- **Tool-Based Execution:** Banking operations use dedicated Python tools instead of relying on generated text for financial data.
- **Explainability:** Execution traces expose the processing workflow.
- **LLM Abstraction:** A modular provider interface supports Gemini and a local fallback implementation.

- ## 🤖 AI and Machine Learning Concepts

BankAI demonstrates the practical application of Artificial Intelligence and LLM-based multi-agent systems in a simulated banking environment.

**Artificial Intelligence and LLM Integration**
- Integrates Google's Gemini API for natural-language interaction and response generation.
- Enables conversational interaction with banking information through user queries.

**Multi-Agent AI Architecture**
- Uses a Supervisor Agent to coordinate specialised agents.
- Distributes banking tasks across Banking, Risk/Fraud and Credit/Loan agents.

**Intent Identification and Routing**
- Identifies banking query categories and directs requests to the appropriate specialised agent.
- Combines deterministic routing logic with LLM capabilities.

**Tool-Based AI Execution**
- Connects agent workflows with Python-based simulated banking tools.
- Retrieves structured customer, transaction and financial information.

**Decision-Making and Risk Analysis**
- Uses configured rules to identify potentially suspicious transactions.
- Evaluates indicative loan eligibility using sample customer financial information.

The project focuses on demonstrating LLM integration, agent orchestration, explainable workflows and rule-based banking decision logic. It does not currently train a separate machine-learning model.

## ⚠️ Limitations

- Uses simulated customer profiles, accounts and transactions.
- Does not connect to real banking infrastructure or execute financial transactions.
- Loan eligibility results are indicative and based on configured sample rules.
- Gemini response time depends on external API availability and performance.

## 🔮 Future Enhancements

- Integration with secure banking APIs.
- Machine-learning-based fraud detection.
- Advanced credit-risk assessment.
- Response caching and asynchronous processing.
- Additional specialised agents and banking workflows.

## 📌 Project Information

| Detail | Information |
|---|---|
| Project | BankAI – Explainable Multi-Agent Banking Assistant |
| Developed As | AI/ML Internship Assignment |
| Organisation | Wrench Wise EduTech |
| Developer | Pavithra S. |
| Demo | [Watch on Loom](https://www.loom.com/share/d134606e74934c3689314146d41860d0) |

---

*Demo recording note: The demonstration was recorded within a limited time, so I may have spoken a little faster than usual. I have covered the architecture, implementation approach and key working features to the best of my ability. Thank you for your understanding.*
