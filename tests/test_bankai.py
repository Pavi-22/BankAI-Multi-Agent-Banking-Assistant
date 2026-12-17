"""Automated tests for BankAI multi-agent routing, Indian banking APIs, and tracing."""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.supervisor_agent import SupervisorAgent
from llm.client import BaseLLMProvider, GeminiProvider, LLMError, LocalFallbackProvider
from tools.banking_tools import (
    check_loan_eligibility,
    detect_suspicious_transactions,
    format_inr,
    format_signed_inr,
    get_account_balance,
    get_declined_transactions,
    get_recent_transactions,
    list_customers,
    normalize_inr_text,
    parse_txn_datetime,
)


class MockCodeFenceLLM(BaseLLMProvider):
    """Mock LLM simulating Gemini returning JSON wrapped in markdown fences."""

    provider_name = "MockGemini"
    model_name = "mock-gemini-2.5-flash"

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        if "Classify the user's banking query" in system_prompt:
            return '```json\n{"intent": "check_account_balance", "reason": "User asked for balance."}\n```'
        return "Your total combined balance is ₹6,49,520.50 across your Salary and Savings accounts."


class MockDollarLeakLLM(BaseLLMProvider):
    """Mock LLM simulating a model slipping into USD formatting or trailing INR."""

    provider_name = "MockGemini"
    model_name = "mock-gemini-2.5-flash"

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        if "Classify the user's banking query" in system_prompt:
            return '{"intent": "check_account_balance", "reason": "Balance request."}'
        return (
            "- Salary Account: $184,520.50 INR\n"
            "- Savings Account: $465,000.00 INR\n"
            "Total Combined Balance: $649,520.50\n"
            "Recent debit: -$2,450.00 | Credit: +$150,000.00"
        )


class TestIndianBankingTools(unittest.TestCase):
    def test_indian_number_formatting_and_normalization(self) -> None:
        self.assertEqual(format_inr(480), "₹480.00")
        self.assertEqual(format_inr(2450.5), "₹2,450.50")
        self.assertEqual(format_inr(150000), "₹1,50,000.00")
        self.assertEqual(format_inr(150000, include_decimals=False), "₹1,50,000")
        self.assertEqual(format_inr(649520.50), "₹6,49,520.50")
        self.assertEqual(format_inr(1800000), "₹18,00,000.00")
        self.assertEqual(format_signed_inr(2450.00, "debit"), "-₹2,450.00")
        self.assertEqual(format_signed_inr(150000.00, "credit"), "+₹1,50,000.00")

        self.assertEqual(normalize_inr_text("$184,520.50 INR"), "₹1,84,520.50")
        self.assertEqual(normalize_inr_text("$465,000.00 INR"), "₹4,65,000.00")
        self.assertEqual(
            normalize_inr_text("Total Combined Balance: $649,520.50"),
            "Total Combined Balance: ₹6,49,520.50",
        )
        self.assertEqual(normalize_inr_text("-$2,450.00"), "-₹2,450.00")
        self.assertEqual(normalize_inr_text("+$150,000.00"), "+₹1,50,000.00")
        self.assertEqual(normalize_inr_text("₹184,520.50 INR"), "₹1,84,520.50")

    def test_indian_customers_and_locations(self) -> None:
        customers = list_customers()
        cities = {c["city"] for c in customers}
        self.assertIn("Bengaluru, Karnataka", cities)
        self.assertIn("Chennai, Tamil Nadu", cities)
        self.assertIn("Mumbai, Maharashtra", cities)
        self.assertIn("Hyderabad, Telangana", cities)

    def test_get_account_balance(self) -> None:
        result = get_account_balance("CUST-1001")
        self.assertEqual(result["customer_name"], "Aarav Sharma")
        self.assertEqual(result["currency"], "INR")
        self.assertEqual(len(result["accounts"]), 2)
        self.assertAlmostEqual(result["total_balance"], 649520.50)
        self.assertEqual(result["formatted_total_balance"], "₹6,49,520.50")

    def test_get_recent_transactions_dd_mm_yyyy_sorted(self) -> None:
        result = get_recent_transactions("CUST-1001", limit=5)
        self.assertEqual(result["currency"], "INR")
        self.assertEqual(len(result["transactions"]), 5)
        dates = [t["date"] for t in result["transactions"]]
        for d in dates:
            self.assertRegex(d, r"^\d{2}-\d{2}-\d{4} \d{2}:\d{2}$")
        parsed = [parse_txn_datetime(d) for d in dates]
        self.assertEqual(parsed, sorted(parsed, reverse=True))

    def test_detect_suspicious_transactions(self) -> None:
        result = detect_suspicious_transactions("CUST-1001")
        flagged_ids = {item["transaction"]["transaction_id"] for item in result["suspicious_transactions"]}
        self.assertIn("TXN-9003", flagged_ids)
        self.assertIn("TXN-9005", flagged_ids)
        self.assertIn("TXN-9006", flagged_ids)
        for item in result["suspicious_transactions"]:
            for reason in item["reasons"]:
                self.assertNotIn("$", reason)

        # Rohan (Mumbai) has a normal dining transaction in Hyderabad that should not trigger false fraud.
        rohan_res = detect_suspicious_transactions("CUST-1003")
        self.assertEqual(rohan_res["suspicious_transactions"], [])

    def test_get_declined_transactions(self) -> None:
        result = get_declined_transactions("CUST-1001")
        declined_ids = {t["transaction_id"] for t in result["declined_transactions"]}
        self.assertEqual(declined_ids, {"TXN-9003", "TXN-9004"})

        result_c2 = get_declined_transactions("CUST-1002")
        self.assertEqual(result_c2["declined_transactions"][0]["decline_reason_code"], "INSUFFICIENT_FUNDS")

        result_c4 = get_declined_transactions("CUST-1004")
        self.assertEqual(result_c4["declined_transactions"][0]["decline_reason_code"], "DAILY_LIMIT_EXCEEDED")

    def test_check_loan_eligibility_inr_rules(self) -> None:
        eligible_res = check_loan_eligibility("CUST-1001")
        self.assertEqual(eligible_res["currency"], "INR")
        self.assertTrue(all(ev["eligible"] for ev in eligible_res["evaluations"]))

        ineligible_res = check_loan_eligibility("CUST-1002", requested_loan_type="personal_loan")
        self.assertEqual(len(ineligible_res["evaluations"]), 1)
        self.assertFalse(ineligible_res["evaluations"][0]["eligible"])

        # Ananya (CUST-1004, CIBIL 685) qualifies for Personal/Auto Loan, not Home Loan (min 700).
        partial_res = check_loan_eligibility("CUST-1004")
        by_key = {ev["product_key"]: ev["eligible"] for ev in partial_res["evaluations"]}
        self.assertTrue(by_key["personal_loan"])
        self.assertTrue(by_key["auto_loan"])
        self.assertFalse(by_key["home_loan"])


class TestMultiAgentWorkflowAndTrace(unittest.TestCase):
    def setUp(self) -> None:
        self.supervisor = SupervisorAgent(LocalFallbackProvider())

    def test_five_suggested_queries_and_real_traces(self) -> None:
        cases = [
            ("What is my current account balance?", "check_account_balance", "Banking Agent", "get_account_balance"),
            ("Show my recent transactions.", "view_recent_transactions", "Banking Agent", "get_recent_transactions"),
            ("Are there any suspicious transactions?", "detect_suspicious_transactions", "Risk/Fraud Agent", "detect_suspicious_transactions"),
            ("Am I eligible for a personal or home loan?", "check_loan_eligibility", "Credit/Loan Agent", "check_loan_eligibility"),
            ("Why was my transaction declined?", "explain_declined_transaction", "Risk/Fraud Agent", "get_declined_transactions"),
        ]

        seen_agents = set()
        for query, expected_intent, expected_agent, expected_tool in cases:
            with self.subTest(query=query):
                result = self.supervisor.process_query(query, "CUST-1001")
                self.assertFalse(result["error"])
                self.assertEqual(result["intent"], expected_intent)
                self.assertEqual(result["selected_agent"], expected_agent)
                seen_agents.add(expected_agent)
                self.assertTrue(len(result["response"]) > 20)
                self.assertIn("₹", result["response"])
                self.assertNotIn("$", result["response"])
                self.assertNotIn("USD", result["response"])
                self.assertIsNone(re.search(r"₹[\d,]+(?:\.\d+)?\s+INR\b", result["response"]))

                # Also check trace descriptions and details contain no $ or USD
                for step in result["trace"]:
                    self.assertNotIn("$", step["description"])
                    self.assertNotIn("USD", step["description"])

                stages = [step["stage"] for step in result["trace"]]
                self.assertEqual(
                    stages,
                    [
                        "User Query Received",
                        "Supervisor Identified Intent",
                        "Selected Specialized Agent",
                        "Banking API/Tool Called",
                        "Data Retrieved & Processed",
                        "Final Response Generated",
                    ],
                )
                tool_step = result["trace"][3]
                self.assertEqual(tool_step["details"]["tool"], expected_tool)

        self.assertEqual(seen_agents, {"Banking Agent", "Risk/Fraud Agent", "Credit/Loan Agent"})

    def test_custom_user_queries(self) -> None:
        custom_cases = [
            ("How much money do I have in my savings account?", "check_account_balance", "Banking Agent"),
            ("Did I receive my NEFT salary deposit recently?", "view_recent_transactions", "Banking Agent"),
            ("Check my CIBIL score and auto loan eligibility", "check_loan_eligibility", "Credit/Loan Agent"),
            ("Why did my card payment fail at Croma?", "explain_declined_transaction", "Risk/Fraud Agent"),
            ("Check for any fraud or unauthorized transfers", "detect_suspicious_transactions", "Risk/Fraud Agent"),
        ]
        for query, expected_intent, expected_agent in custom_cases:
            with self.subTest(query=query):
                result = self.supervisor.process_query(query, "CUST-1001")
                self.assertFalse(result["error"])
                self.assertEqual(result["intent"], expected_intent)
                self.assertEqual(result["selected_agent"], expected_agent)
                self.assertIn("₹", result["response"])
                self.assertNotIn("$", result["response"])
                self.assertNotIn("USD", result["response"])
                self.assertIsNone(re.search(r"₹[\d,]+(?:\.\d+)?\s+INR\b", result["response"]))

                # Also check trace descriptions and details contain no $ or USD
                for step in result["trace"]:
                    self.assertNotIn("$", step["description"])
                    self.assertNotIn("USD", step["description"])

    def test_conversational_messages_do_not_call_banking_agents(self) -> None:
        cases = [
            ("Hi", "greeting"),
            ("Hello", "greeting"),
            ("Hey", "greeting"),
            ("Good morning", "greeting"),
            ("Good evening", "greeting"),
            ("Thank you", "gratitude"),
            ("How are you?", "general_inquiry"),
        ]
        for query, expected_intent in cases:
            with self.subTest(query=query):
                result = self.supervisor.process_query(query, "CUST-1001")
                self.assertFalse(result["error"])
                self.assertEqual(result["intent"], expected_intent)
                self.assertEqual(result["selected_agent"], "Supervisor Agent")
                self.assertNotIn("Banking API/Tool Called", [step["stage"] for step in result["trace"]])
                self.assertIn("Supervisor", result["trace"][-1]["actor"])
                self.assertTrue(result["response"])

    def test_local_fallback_answers_conversational_questions(self) -> None:
        provider = LocalFallbackProvider()
        greeting = provider.generate("General assistant", "Hi")
        thanks = provider.generate("General assistant", "Thank you")
        capabilities = provider.generate("General assistant", "What can you do?")

        self.assertIn("Hello", greeting)
        self.assertIn("welcome", thanks)
        self.assertIn("offline demo mode", capabilities)
        self.assertNotIn("rule-based-v1", provider.model_name)

    def test_no_usd_or_dollar_symbols_in_project(self) -> None:
        files_to_scan = [
            PROJECT_ROOT / "app.py",
            PROJECT_ROOT / "data" / "sample_bank_data.json",
            PROJECT_ROOT / "tools" / "banking_tools.py",
            PROJECT_ROOT / "agents" / "banking_agent.py",
            PROJECT_ROOT / "agents" / "risk_agent.py",
            PROJECT_ROOT / "agents" / "credit_agent.py",
            PROJECT_ROOT / "agents" / "supervisor_agent.py",
            PROJECT_ROOT / "llm" / "client.py",
        ]
        for file_path in files_to_scan:
            text = file_path.read_text(encoding="utf-8")
            self.assertIsNone(
                re.search(r"\$\s*[\d,.]|\bUSD\b|\bChecking\b", text) if file_path.suffix == ".json"
                else re.search(r"\$\s*[\d,.]|\bUSD\b", text),
                f"Found USD/dollar reference in {file_path}",
            )
            if file_path.suffix == ".json":
                self.assertNotIn("$", text, f"Found '$' in {file_path}")

    def test_llm_dollar_leak_is_normalized_to_inr(self) -> None:
        supervisor = SupervisorAgent(MockDollarLeakLLM())
        result = supervisor.process_query("What is my current account balance?", "CUST-1001")
        self.assertNotIn("$", result["response"])
        self.assertNotIn("USD", result["response"])
        self.assertIn("₹1,84,520.50", result["response"])
        self.assertIn("₹4,65,000.00", result["response"])
        self.assertIn("₹6,49,520.50", result["response"])
        self.assertIn("-₹2,450.00", result["response"])
        self.assertIn("+₹1,50,000.00", result["response"])
        self.assertIsNone(re.search(r"₹[\d,]+(?:\.\d+)?\s+INR\b", result["response"]))

    def test_code_fenced_llm_json_parsing(self) -> None:
        supervisor = SupervisorAgent(MockCodeFenceLLM())
        result = supervisor.process_query("How much money do I have?", "CUST-1001")
        self.assertEqual(result["intent"], "check_account_balance")
        self.assertEqual(result["selected_agent"], "Banking Agent")
        self.assertIn("₹6,49,520.50", result["response"])

    def test_invalid_customer_error_recorded_in_trace(self) -> None:
        result = self.supervisor.process_query("Check my balance", "CUST-9999")
        self.assertTrue(result["error"])
        self.assertEqual(result["trace"][-1]["stage"], "Execution Error")
        self.assertIn("CUST-9999", result["response"])

    def test_missing_gemini_key_raises_llm_error(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            with self.assertRaises(LLMError):
                GeminiProvider()


if __name__ == "__main__":
    unittest.main()
