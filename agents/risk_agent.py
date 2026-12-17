"""Risk/Fraud Agent: Detects suspicious transactions and explains declined payments."""

from __future__ import annotations

import json
from typing import Any, Dict

from llm.client import BaseLLMProvider
from tools.banking_tools import detect_suspicious_transactions, format_inr, get_declined_transactions
from utils.trace import ExecutionTrace


RISK_SYSTEM_PROMPT = """You are the Risk/Fraud Agent for BankAI, a professional Indian digital banking security specialist.
Your job is to clearly explain fraud alerts or declined transactions using ONLY the verified records in DATA_JSON.
- Format all currency values in Indian Rupees (₹) using Indian comma grouping (e.g., ₹1,85,000.00). Prefer the pre-formatted ₹ fields in DATA_JSON (formatted_amount, formatted_daily_card_limit, formatted_primary_account_balance).
- Never append "INR" after the ₹ symbol (write ₹1,85,000.00, not ₹1,85,000.00 INR). Always use ₹ and never use foreign currency symbols.
- Display all dates in DD-MM-YYYY format.
- For suspicious transactions: list each flagged transaction, its amount, location, risk level, and the exact rule reasons triggered, plus a clear next step for the customer.
- For declined transactions: explain the exact decline reason code, plain-English explanation, and helpful next step (such as adjusting daily card/UPI limits, verifying international purchases, or funding the account).
- Never invent transactions or security rules not present in DATA_JSON."""


class RiskAgent:
    """Specialized agent for fraud detection and declined transaction explanations."""

    name = "Risk/Fraud Agent"

    def __init__(self, llm: BaseLLMProvider) -> None:
        self.llm = llm

    def handle(
        self,
        intent: str,
        user_query: str,
        customer_id: str,
        trace: ExecutionTrace,
    ) -> str:
        """Run fraud or decline analysis and generate an explainable response."""
        if intent == "explain_declined_transaction":
            trace.add_step(
                stage="Banking API/Tool Called",
                actor=self.name,
                description="Called simulated API: get_declined_transactions",
                details={"tool": "get_declined_transactions", "customer_id": customer_id},
            )
            data: Dict[str, Any] = get_declined_transactions(customer_id)
            declined_count = len(data["declined_transactions"])
            trace.add_step(
                stage="Data Retrieved & Processed",
                actor=self.name,
                description=f"Found {declined_count} declined transaction(s) with decline reason codes.",
                details={
                    "declined_count": declined_count,
                    "daily_card_limit": format_inr(data["daily_card_limit"]),
                },
            )
        else:
            trace.add_step(
                stage="Banking API/Tool Called",
                actor=self.name,
                description="Called simulated API: detect_suspicious_transactions",
                details={"tool": "detect_suspicious_transactions", "customer_id": customer_id},
            )
            data = detect_suspicious_transactions(customer_id)
            flagged_count = len(data["suspicious_transactions"])
            trace.add_step(
                stage="Data Retrieved & Processed",
                actor=self.name,
                description=(
                    f"Analyzed {data['total_checked']} transaction(s) against fraud rules; "
                    f"flagged {flagged_count} suspicious item(s)."
                ),
                details={
                    "total_checked": data["total_checked"],
                    "flagged_count": flagged_count,
                    "home_location": data["home_location"],
                },
            )

        user_prompt = (
            f"Customer Question: {user_query}\n\n"
            f"DATA_JSON:\n{json.dumps(data, indent=2)}"
        )
        response = self.llm.generate(RISK_SYSTEM_PROMPT, user_prompt)
        trace.add_step(
            stage="Final Response Generated",
            actor=self.name,
            description=f"Generated security explanation via {self.llm.provider_name} ({self.llm.model_name}).",
            details={"provider": self.llm.provider_name, "model": self.llm.model_name},
        )
        return response
