"""Banking Agent: Handles account balance and recent transaction inquiries."""

from __future__ import annotations

import json
from typing import Any, Dict

from llm.client import BaseLLMProvider
from tools.banking_tools import format_inr, get_account_balance, get_recent_transactions
from utils.trace import ExecutionTrace


BANKING_SYSTEM_PROMPT = """You are the Banking Agent for BankAI, a professional Indian digital banking assistant.
Your job is to answer the customer's question clearly using ONLY the verified account or transaction data in DATA_JSON.
- Format all currency values in Indian Rupees (₹) using Indian comma grouping (e.g., ₹1,84,520.50). Prefer the pre-formatted ₹ fields in DATA_JSON (formatted_balance, formatted_total_balance, formatted_signed_amount).
- Never append "INR" after the ₹ symbol (write ₹1,84,520.50, not ₹1,84,520.50 INR). Always use ₹ and never use foreign currency symbols.
- For transactions, display debits as -₹2,450.00 and credits as +₹1,50,000.00, and display all dates in DD-MM-YYYY format.
- List date, merchant, amount, status, and location clearly.
- Never invent account numbers, balances, or transactions not present in DATA_JSON.
- Keep your tone helpful, clear, and concise."""


class BankingAgent:
    """Specialized agent for account balances and transaction history."""

    name = "Banking Agent"

    def __init__(self, llm: BaseLLMProvider) -> None:
        self.llm = llm

    def handle(
        self,
        intent: str,
        user_query: str,
        customer_id: str,
        trace: ExecutionTrace,
    ) -> str:
        """Execute the appropriate banking tool and generate a natural-language answer."""
        if intent == "check_account_balance":
            trace.add_step(
                stage="Banking API/Tool Called",
                actor=self.name,
                description="Called simulated API: get_account_balance",
                details={"tool": "get_account_balance", "customer_id": customer_id},
            )
            data: Dict[str, Any] = get_account_balance(customer_id)
            trace.add_step(
                stage="Data Retrieved & Processed",
                actor=self.name,
                description=(
                    f"Retrieved {len(data['accounts'])} account(s) with total balance "
                    f"{format_inr(data['total_balance'])}."
                ),
                details={
                    "accounts_count": len(data["accounts"]),
                    "total_balance": format_inr(data["total_balance"]),
                },
            )
        else:
            trace.add_step(
                stage="Banking API/Tool Called",
                actor=self.name,
                description="Called simulated API: get_recent_transactions",
                details={"tool": "get_recent_transactions", "customer_id": customer_id, "limit": 8},
            )
            data = get_recent_transactions(customer_id, limit=8)
            trace.add_step(
                stage="Data Retrieved & Processed",
                actor=self.name,
                description=(
                    f"Retrieved {len(data['transactions'])} recent transaction(s) "
                    f"(out of {data['total_available']} total)."
                ),
                details={"returned_count": len(data["transactions"])},
            )

        user_prompt = (
            f"Customer Question: {user_query}\n\n"
            f"DATA_JSON:\n{json.dumps(data, indent=2)}"
        )
        response = self.llm.generate(BANKING_SYSTEM_PROMPT, user_prompt)
        trace.add_step(
            stage="Final Response Generated",
            actor=self.name,
            description=f"Generated customer response via {self.llm.provider_name} ({self.llm.model_name}).",
            details={"provider": self.llm.provider_name, "model": self.llm.model_name},
        )
        return response
