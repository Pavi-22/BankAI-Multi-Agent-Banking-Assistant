
"""Supervisor/Orchestrator Agent: Classifies user intent and routes to specialized agents."""

from __future__ import annotations

import re
from typing import Any, Dict

from agents.banking_agent import BankingAgent
from agents.credit_agent import CreditAgent
from agents.risk_agent import RiskAgent
from llm.client import BaseLLMProvider, LLMError
from tools.banking_tools import normalize_inr_text
from utils.trace import ExecutionTrace


SUPERVISOR_GENERAL_PROMPT = """You are BankAI, an intelligent, helpful and transparent AI assistant.

Answer the user's question directly, naturally and concisely.

Instructions:
- Handle general questions, unfamiliar questions, greetings and follow-up questions.
- Do not restrict yourself to banking topics.
- If a question is outside banking, still provide a useful answer.
- Never claim to have accessed account information unless a banking tool supplied it.
- Never invent balances, transactions, customer details or loan eligibility.
- If you cannot perform an action, explain the limitation clearly.
- Use Indian Rupees (₹) when discussing Indian currency.
- Keep answers clear, friendly and reasonably short.
"""


INTENT_TO_AGENT = {
    "check_account_balance": "Banking Agent",
    "view_recent_transactions": "Banking Agent",
    "detect_suspicious_transactions": "Risk/Fraud Agent",
    "explain_declined_transaction": "Risk/Fraud Agent",
    "check_loan_eligibility": "Credit/Loan Agent",
    "general_inquiry": "Supervisor Agent",
}


class SupervisorAgent:
    """Orchestrates query understanding, agent routing, and execution tracing."""

    name = "Supervisor Agent"

    def __init__(self, llm: BaseLLMProvider) -> None:
        self.llm = llm
        self.banking_agent = BankingAgent(llm)
        self.risk_agent = RiskAgent(llm)
        self.credit_agent = CreditAgent(llm)

    @staticmethod
    def _classify_intent_fast(query: str):
        q = query.lower()

        # Declined payments
        if any(w in q for w in [
            "declined", "rejected", "failed payment",
            "payment failed", "blocked card"
        ]):
            return "explain_declined_transaction", "Matched declined-payment keywords."

        # Fraud and suspicious activity
        if any(w in q for w in [
            "suspicious", "fraud", "unauthorized",
            "scam", "hack", "unusual transaction"
        ]):
            return "detect_suspicious_transactions", "Matched security keywords."

        # Loan queries
        if any(w in q for w in [
            "loan", "cibil", "credit score",
            "eligibility", "borrow", "interest rate"
        ]):
            return "check_loan_eligibility", "Matched loan keywords."

        # Transaction queries
        if any(w in q for w in [
            "transaction", "transactions", "history",
            "recent", "spending", "spent", "upi",
            "neft", "imps", "statement", "purchase"
        ]):
            return "view_recent_transactions", "Matched transaction keywords."

        # Balance queries
        if any(w in q for w in [
            "balance", "how much money", "account funds",
            "savings account", "salary account", "available funds"
        ]):
            return "check_account_balance", "Matched balance keywords."

        return None, None

    def process_query(self, user_query: str, customer_id: str) -> Dict[str, Any]:
        """Process queries using fast routing and direct Gemini responses."""

        trace = ExecutionTrace()
        query = user_query.strip()

        trace.add_step(
            stage="User Query Received",
            actor=self.name,
            description=f'Received query for customer {customer_id}: "{query}"',
            details={
                "customer_id": customer_id,
                "query_length": len(query),
            },
        )

        if not query:
            return {
                "response": "Please enter a question so I can assist you.",
                "intent": "invalid_input",
                "selected_agent": self.name,
                "trace": trace.to_list(),
                "error": False,
            }

        # Instant greeting handling
        normalized_query = re.sub(
            r"[^\w\s]", "", query.casefold()
        )
        normalized_query = re.sub(
            r"\s+", " ", normalized_query
        ).strip()

        if normalized_query in {
            "hi", "hello", "hey", "good morning",
            "good afternoon", "good evening"
        }:
            trace.add_step(
                stage="Supervisor Identified Intent",
                actor=self.name,
                description="Greeting recognized locally without Gemini.",
                details={
                    "intent": "general_inquiry",
                    "routing": "local",
                },
            )

            trace.add_step(
                stage="Final Response Generated",
                actor=self.name,
                description="Generated greeting locally.",
            )

            return {
                "response": (
                    "Hello! I'm BankAI, your intelligent banking assistant. "
                    "How can I help you today?"
                ),
                "intent": "general_inquiry",
                "selected_agent": self.name,
                "trace": trace.to_list(),
                "error": False,
            }

        try:
            # Fast local routing for known banking questions
            intent, reason = self._classify_intent_fast(query)

            if intent is None:
                # Unknown questions go directly to Gemini.
                # No separate classification API call.
                intent = "general_inquiry"
                selected_agent = self.name

                trace.add_step(
                    stage="Supervisor Identified Intent",
                    actor=self.name,
                    description="General or unfamiliar question routed directly to Gemini.",
                    details={
                        "intent": intent,
                        "routing": "direct_llm",
                    },
                )

                trace.add_step(
                    stage="Selected Specialized Agent",
                    actor=self.name,
                    description="Supervisor handles the question directly.",
                    details={
                        "selected_agent": selected_agent,
                    },
                )

                response_text = self.llm.generate(
                    SUPERVISOR_GENERAL_PROMPT,
                    query,
                    temperature=0.3,
                )

                trace.add_step(
                    stage="Final Response Generated",
                    actor=self.name,
                    description="Generated direct Gemini response.",
                    details={
                        "provider": self.llm.provider_name,
                        "model": self.llm.model_name,
                    },
                )

            else:
                selected_agent = INTENT_TO_AGENT[intent]

                trace.add_step(
                    stage="Supervisor Identified Intent",
                    actor=self.name,
                    description=f"Identified intent '{intent}' ({reason})",
                    details={
                        "intent": intent,
                        "routing": "fast_local",
                    },
                )

                trace.add_step(
                    stage="Selected Specialized Agent",
                    actor=self.name,
                    description=f"Routed request to {selected_agent}.",
                    details={
                        "selected_agent": selected_agent,
                    },
                )

                if selected_agent == self.banking_agent.name:
                    response_text = self.banking_agent.handle(
                        intent, query, customer_id, trace
                    )

                elif selected_agent == self.risk_agent.name:
                    response_text = self.risk_agent.handle(
                        intent, query, customer_id, trace
                    )

                elif selected_agent == self.credit_agent.name:
                    response_text = self.credit_agent.handle(
                        intent, query, customer_id, trace
                    )

                else:
                    response_text = self.llm.generate(
                        SUPERVISOR_GENERAL_PROMPT,
                        query,
                        temperature=0.3,
                    )

            response_text = normalize_inr_text(response_text)

            return {
                "response": response_text,
                "intent": intent,
                "selected_agent": selected_agent,
                "trace": trace.to_list(),
                "error": False,
            }

        except (LLMError, ValueError, FileNotFoundError) as exc:
            print(f"[BANKAI ERROR] {type(exc).__name__}: {exc}", flush=True)
            trace.add_step(
                stage="Execution Error",
                actor=self.name,
                description=f"Stopped due to error: {exc}",
                details={
                    "error_type": type(exc).__name__,
                },
            )

            return {
                "response": (
                    "I'm having trouble connecting to my AI service right now. "
                    "Please try again in a moment."
                ),
                "intent": "error",
                "selected_agent": self.name,
                "trace": trace.to_list(),
                "error": True,
            }

       
            
        except Exception as exc:
            print(
                f"[BANKAI UNEXPECTED ERROR] {type(exc).__name__}: {exc}",
                flush=True,
            )

            trace.add_step(
                stage="Unexpected Error",
                actor=self.name,
                description=f"Unexpected failure: {exc}",
                details={
                    "error_type": type(exc).__name__,
                },
            )

            return {
                "response": (
                    "Something went wrong while processing your question. "
                    "Please try again."
                ),
                "intent": "error",
                "selected_agent": self.name,
                "trace": trace.to_list(),
                "error": True,
            }
