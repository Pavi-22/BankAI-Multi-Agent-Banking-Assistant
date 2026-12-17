"""Credit/Loan Agent: Evaluates loan eligibility using simulated credit and income data."""

from __future__ import annotations

import json
from typing import Optional

from llm.client import BaseLLMProvider
from tools.banking_tools import check_loan_eligibility
from utils.trace import ExecutionTrace


CREDIT_SYSTEM_PROMPT = """You are the Credit/Loan Agent for BankAI, a professional Indian digital banking advisor.
Your job is to explain loan eligibility clearly using ONLY the verified credit profile and underwriting evaluation in DATA_JSON.
- Format all currency values in Indian Rupees (₹) using Indian comma grouping (e.g., ₹18,00,000.00). Prefer the pre-formatted ₹ fields in DATA_JSON (formatted_annual_income, formatted_estimated_max_amount).
- Never append "INR" after the ₹ symbol (write ₹18,00,000.00, not ₹18,00,000.00 INR). Always use ₹ and never use foreign currency symbols.
- State the customer's CIBIL / credit score, annual income in ₹, and debt-to-income (DTI) percentage clearly.
- Clearly state whether the customer is Eligible or Not Eligible for each evaluated loan product, including estimated max loan amount in ₹ and base interest rate (APR) when eligible, or specific improvement reasons when not eligible.
- Never invent loan terms, scores, or numbers not present in DATA_JSON."""


class CreditAgent:
    """Specialized agent for loan eligibility and credit assessments."""

    name = "Credit/Loan Agent"

    def __init__(self, llm: BaseLLMProvider) -> None:
        self.llm = llm

    @staticmethod
    def _detect_requested_loan_type(user_query: str) -> Optional[str]:
        q = user_query.lower()
        if "auto" in q or "car" in q or "vehicle" in q:
            return "auto_loan"
        if "home" in q or "mortgage" in q or "house" in q:
            return "home_loan"
        if "personal" in q:
            return "personal_loan"
        return None

    def handle(
        self,
        intent: str,
        user_query: str,
        customer_id: str,
        trace: ExecutionTrace,
    ) -> str:
        """Check loan eligibility and explain underwriting results."""
        requested_type = self._detect_requested_loan_type(user_query)
        trace.add_step(
            stage="Banking API/Tool Called",
            actor=self.name,
            description="Called simulated API: check_loan_eligibility",
            details={
                "tool": "check_loan_eligibility",
                "customer_id": customer_id,
                "requested_loan_type": requested_type or "all_products",
            },
        )
        data = check_loan_eligibility(customer_id, requested_loan_type=requested_type)
        eligible_products = [ev["loan_name"] for ev in data["evaluations"] if ev["eligible"]]
        trace.add_step(
            stage="Data Retrieved & Processed",
            actor=self.name,
            description=(
                f"Evaluated {len(data['evaluations'])} loan product(s) "
                f"(Credit Score: {data['credit_profile']['credit_score']}, "
                f"DTI: {data['dti_percentage']}%). Eligible for {len(eligible_products)}."
            ),
            details={
                "credit_score": data["credit_profile"]["credit_score"],
                "dti_percentage": data["dti_percentage"],
                "eligible_products": eligible_products,
            },
        )

        user_prompt = (
            f"Customer Question: {user_query}\n\n"
            f"DATA_JSON:\n{json.dumps(data, indent=2)}"
        )
        response = self.llm.generate(CREDIT_SYSTEM_PROMPT, user_prompt)
        trace.add_step(
            stage="Final Response Generated",
            actor=self.name,
            description=f"Generated loan eligibility report via {self.llm.provider_name} ({self.llm.model_name}).",
            details={"provider": self.llm.provider_name, "model": self.llm.model_name},
        )
        return response
