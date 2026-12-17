# BankAI â€“ An Explainable Multi-Agent Banking Assistant

BankAI is a clean, modular Python + Streamlit chatbot that demonstrates an **explainable multi-agent banking architecture**. Every user query is routed by a Supervisor Agent to a specialized banking agent, backed by simulated banking APIs and a live **Agent Execution Flow** trace.

## Architecture Overview

```text
User Query (Streamlit Chat UI)
        â”‚
        â–¼
Supervisor Agent (agents/supervisor_agent.py)
  â”œâ”€ Classifies intent via modular LLM (llm/client.py)
  â””â”€ Routes to specialized agent:
        â”œâ”€â”€ Banking Agent (agents/banking_agent.py)
        â”‚     â”œâ”€â”€ get_account_balance()
        â”‚     â””â”€â”€ get_recent_transactions()
        â”œâ”€â”€ Risk/Fraud Agent (agents/risk_agent.py)
        â”‚     â”œâ”€â”€ detect_suspicious_transactions()
        â”‚     â””â”€â”€ get_declined_transactions()
        â””â”€â”€ Credit/Loan Agent (agents/credit_agent.py)
              â””â”€â”€ check_loan_eligibility()
        â”‚
        â–¼
ExecutionTrace (utils/trace.py) â”€â”€â–º "View Agent Execution Flow" Expander
```

## Project Structure

```text
bankai/
â”œâ”€â”€ app.py                      # Single Streamlit chatbot interface
â”œâ”€â”€ requirements.txt            # Python dependencies
â”œâ”€â”€ .env.example                # Environment variable template
â”œâ”€â”€ data/
â”‚   â””â”€â”€ sample_bank_data.json   # Simulated customer accounts, transactions & credit profiles
â”œâ”€â”€ llm/
â”‚   â””â”€â”€ client.py               # Modular LLMProvider interface (Gemini + Local fallback)
â”œâ”€â”€ tools/
â”‚   â””â”€â”€ banking_tools.py        # Simulated banking APIs
â”œâ”€â”€ utils/
â”‚   â””â”€â”€ trace.py                # Real-time backend ExecutionTrace recorder
â”œâ”€â”€ agents/
â”‚   â”œâ”€â”€ supervisor_agent.py     # Intent detection & routing
â”‚   â”œâ”€â”€ banking_agent.py        # Balance & transaction history
â”‚   â”œâ”€â”€ risk_agent.py           # Fraud detection & declined transaction explanations
â”‚   â””â”€â”€ credit_agent.py         # Loan eligibility evaluation
â””â”€â”€ tests/
    â””â”€â”€ test_bankai.py          # Automated unit & workflow tests
```

## Supported Use Cases

1. **Check account balance** â€” `"What is my current account balance?"`
2. **View recent transactions** â€” `"Show my recent transactions"`
3. **Detect suspicious transactions** â€” `"Are there any suspicious transactions?"`
4. **Explain declined transactions** â€” `"Why was my transaction declined?"`
5. **Check loan eligibility** â€” `"Am I eligible for a personal or home loan?"`

## Local Setup & Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Gemini API key:
   ```bash
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-2.5-flash
   LLM_PROVIDER=gemini
   ```
   *(Optional: set `LLM_PROVIDER=local` in `.env` to test the entire multi-agent pipeline offline without an API key.)*

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

4. **Run tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

