
"""Modular LLM provider interface and implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import os
import re
import time
from typing import Iterator, Optional

from dotenv import load_dotenv
import requests

from tools.banking_tools import format_inr, format_signed_inr


class LLMError(Exception):
    """Raised when an LLM provider fails."""


class BaseLLMProvider(ABC):
    """Abstract base class for all LLM providers."""

    provider_name = "base"
    model_name = "unknown"

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        """Generate a text response."""



class GeminiProvider(BaseLLMProvider):
    """Fast Google Gemini provider using streaming REST."""

    provider_name = "Gemini"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self.api_key = (
            api_key or os.getenv("GEMINI_API_KEY", "")
        ).strip()

        self.model_name = (
            model_name
            or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        ).strip()

        self.stream_callback = None

        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise LLMError(
                "GEMINI_API_KEY is not configured. "
                "Please add a valid Gemini API key to your .env file."
            )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        """Generate a response and measure latency."""

        start = time.perf_counter()
        chunks = []

        print(
            f"[TIMING] Gemini request started | Model: {self.model_name}",
            flush=True,
        )

        print(
            f"[PROMPT] System: {len(system_prompt)} chars | "
            f"User: {len(user_prompt)} chars",
            flush=True,
        )

        first_chunk = True

        for chunk in self.generate_stream(
            system_prompt,
            user_prompt,
            temperature,
        ):
            if first_chunk:
                elapsed = time.perf_counter() - start
                print(
                    f"[TIMING] First response text: {elapsed:.2f}s",
                    flush=True,
                )
                first_chunk = False

            chunks.append(chunk)

            if self.stream_callback:
                self.stream_callback("".join(chunks))

        result = "".join(chunks).strip()
        result = result.replace("â¹", "₹").replace("Ã¢Â‚Â¹", "₹")

        elapsed = time.perf_counter() - start

        print(
            f"[TIMING] Total Gemini response: {elapsed:.2f}s",
            flush=True,
        )

        if not result:
            raise LLMError("Gemini returned an empty response.")

        return result

    def generate_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Stream text from Gemini with minimal thinking."""

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:streamGenerateContent?alt=sse"
        )

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        payload = {
            "systemInstruction": {
                "parts": [{"text": system_prompt}]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_prompt}],
                }
            ],
            "generationConfig": {
                "maxOutputTokens": 512,
                "thinkingConfig": {
                    "thinkingLevel": "MINIMAL"
                },
            },
        }

        try:
            print("[BankAI] Starting Gemini streaming...", flush=True)

            with requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=(5, 90),
                stream=True,
            ) as resp:

                print(
                    f"[BankAI] Gemini HTTP status: {resp.status_code}",
                    flush=True,
                )

                if resp.status_code != 200:
                    raise LLMError(
                        f"Gemini API HTTP {resp.status_code}: "
                        f"{resp.text[:1500]}"
                    )

                received_text = False

                for line in resp.iter_lines(decode_unicode=True):

                    if not line:
                        continue

                    if isinstance(line, bytes):
                        line = line.decode("utf-8")

                    if not line.startswith("data:"):
                        continue

                    raw_data = line[5:].strip()

                    if not raw_data or raw_data == "[DONE]":
                        continue

                    try:
                        data = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue

                    candidates = data.get("candidates", [])

                    if not candidates:
                        continue

                    parts = (
                        candidates[0]
                        .get("content", {})
                        .get("parts", [])
                    )

                    for part in parts:
                        chunk = part.get("text", "")

                        if chunk:
                            received_text = True
                            yield chunk

                if not received_text:
                    raise LLMError(
                        "Gemini returned no streaming text."
                    )

        except LLMError:
            raise

        except requests.RequestException as exc:
            raise LLMError(
                f"Gemini network/request error: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _generate_with_sdk(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=90000),
        )

        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=512,
                    thinking_config=types.ThinkingConfig(
                        thinking_level="MINIMAL"
                    ),
                ),
            )

            result = (response.text or "").strip()

            if not result:
                raise LLMError("Gemini returned an empty response.")

            return result

        except LLMError:
            raise

        except Exception as exc:
            raise LLMError(
                f"Gemini SDK call failed: {exc}"
            ) from exc

    def _generate_with_rest(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> str:

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent"
        )

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        payload = {
            "systemInstruction": {
                "parts": [{"text": system_prompt}]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_prompt}],
                }
            ],
            "generationConfig": {
                "maxOutputTokens": 512,
                "thinkingConfig": {
                    "thinkingLevel": "MINIMAL"
                },
            },
        }

        try:
            resp = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=(5, 90),
            )

            if resp.status_code != 200:
                raise LLMError(
                    f"Gemini API HTTP {resp.status_code}: "
                    f"{resp.text[:1500]}"
                )

            data = resp.json()
            candidates = data.get("candidates", [])

            if not candidates:
                raise LLMError(
                    "Gemini returned no response candidates."
                )

            parts = candidates[0].get("content", {}).get("parts", [])

            result = "".join(
                part.get("text", "") for part in parts
            ).strip()

            if not result:
                raise LLMError("Gemini returned empty text.")

            return result

        except LLMError:
            raise

        except requests.RequestException as exc:
            raise LLMError(
                f"Gemini network error: {exc}"
            ) from exc



class LocalFallbackProvider(BaseLLMProvider):
    """Deterministic offline provider for local testing."""

    provider_name = "LocalFallback"
    model_name = "offline deterministic rules"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:

        q = user_prompt.lower()

        if any(word in q for word in ["bye", "goodbye", "see you"]):
            return "Thank you for using BankAI! Have a great day."

        if "Classify the user's banking query" in system_prompt:
            return self._classify_intent_locally(user_prompt)

        return self._format_agent_response(system_prompt, user_prompt)

    @staticmethod
    def _classify_intent_locally(user_prompt: str) -> str:
        q = user_prompt.lower()

        if any(w in q for w in [
            "declined", "rejected", "failed", "fail", "blocked",
            "why did my card", "why was my payment"
        ]):
            intent, agent = (
                "explain_declined_transaction", "Risk/Fraud Agent"
            )

        elif any(w in q for w in [
            "suspicious", "fraud", "unusual", "hack", "scam",
            "risk", "unauthorized", "alert"
        ]):
            intent, agent = (
                "detect_suspicious_transactions", "Risk/Fraud Agent"
            )

        elif any(w in q for w in [
            "loan", "cibil", "credit score", "eligible",
            "eligibility", "mortgage", "borrow", "apr",
            "interest rate"
        ]):
            intent, agent = (
                "check_loan_eligibility", "Credit/Loan Agent"
            )

        elif any(w in q for w in [
            "transaction", "transactions", "history", "recent",
            "spent", "spending", "statement", "upi", "neft",
            "imps", "salary", "deposit", "purchase"
        ]):
            intent, agent = (
                "view_recent_transactions", "Banking Agent"
            )

        elif any(w in q for w in [
            "balance", "account", "how much", "savings",
            "checking", "current", "funds", "money"
        ]):
            intent, agent = (
                "check_account_balance", "Banking Agent"
            )

        else:
            intent, agent = "general_inquiry", "Supervisor Agent"

        return json.dumps({
            "intent": intent,
            "selected_agent": agent,
            "reason": f"Matched local routing keywords for '{intent}'.",
        })

    @staticmethod
    def _format_agent_response(
        system_prompt: str,
        user_prompt: str,
    ) -> str:

        marker = "DATA_JSON:"

        if marker in user_prompt:
            raw_json = user_prompt.split(marker, 1)[1].strip()

            try:
                data = json.loads(raw_json)
            except json.JSONDecodeError:
                data = {}
        else:
            data = {}

        if "Banking Agent" in system_prompt and "accounts" in data:
            lines = [
                f"Here is the account balance summary for "
                f"**{data.get('customer_name', 'Customer')}**:"
            ]

            for acc in data["accounts"]:
                lines.append(
                    f"- **{acc['account_type']} ({acc['masked_number']})**: "
                    f"**{format_inr(acc['balance'])}** · {acc['status']}"
                )

            lines.append(
                f"\n**Total Combined Balance:** "
                f"**{format_inr(data.get('total_balance', 0))}**"
            )

            return "\n".join(lines)

        if "Banking Agent" in system_prompt and "transactions" in data:
            txns = data["transactions"]

            lines = [
                f"Here are your **{len(txns)}** most recent transactions:"
            ]

            for t in txns:
                status_tag = (
                    " `[DECLINED]`"
                    if t["status"] == "declined"
                    else ""
                )

                signed_amt = format_signed_inr(
                    t["amount"], t["type"]
                )

                lines.append(
                    f"- **{t['date']}** — {t['merchant']} "
                    f"({t['category']}): **{signed_amt}** · "
                    f"{t['location']}{status_tag}"
                )

            return "\n".join(lines)

        if (
            "Risk/Fraud Agent" in system_prompt
            and "suspicious_transactions" in data
        ):
            flagged = data["suspicious_transactions"]

            if not flagged:
                return (
                    "Good news: no suspicious transactions were detected "
                    "in your recent activity."
                )

            lines = [
                f"I reviewed **{data.get('total_checked', 0)}** "
                f"transactions and flagged **{len(flagged)}** suspicious item(s):"
            ]

            for item in flagged:
                txn = item["transaction"]
                reasons = "; ".join(item["reasons"])

                lines.append(
                    f"- **{txn['transaction_id']}** ({txn['date']}) — "
                    f"**{txn['merchant']}** for "
                    f"**{format_inr(txn['amount'])}** in {txn['location']} "
                    f"(Risk: **{item['risk_level']}**, "
                    f"Status: {txn['status']})\n"
                    f"  - *Why flagged:* {reasons}"
                )

            lines.append(
                "\n**Recommended Action:** Please confirm if you recognize "
                "these transactions. If not, freeze your card/UPI access "
                "immediately via BankAI Security or call 1930."
            )

            return "\n".join(lines)

        if (
            "Risk/Fraud Agent" in system_prompt
            and "declined_transactions" in data
        ):
            declined = data["declined_transactions"]

            if not declined:
                return "You have no declined transactions on record."

            lines = [
                f"I found **{len(declined)}** declined transaction(s) "
                f"on your account:"
            ]

            for t in declined:
                lines.append(
                    f"- **{t['transaction_id']}** ({t['date']}) — "
                    f"**{t['merchant']}** for "
                    f"**{format_inr(t['amount'])}** ({t['channel']})\n"
                    f"  - *Reason Code:* `{t['decline_reason_code']}`\n"
                    f"  - *Explanation:* {t['decline_reason']}"
                )

            return "\n".join(lines)

        if (
            "Credit/Loan Agent" in system_prompt
            and "evaluations" in data
        ):
            profile = data.get("credit_profile", {})

            lines = [
                f"Here is your loan eligibility evaluation "
                f"(CIBIL / Credit Score: **{profile.get('credit_score')}**, "
                f"Annual Income: "
                f"**{format_inr(profile.get('annual_income', 0))}**, "
                f"Debt-to-Income Ratio: "
                f"**{data.get('dti_percentage', 0):.1f}%**):"
            ]

            for ev in data["evaluations"]:
                status = "Eligible" if ev["eligible"] else "Not Eligible"

                lines.append(
                    f"- **{ev['loan_name']}**: **{status}**"
                )

                if ev["eligible"]:
                    lines.append(
                        f"  - Estimated max amount: "
                        f"**{format_inr(ev['estimated_max_amount'])}** | "
                        f"Starting APR: **{ev['base_apr']}% p.a.**"
                    )
                else:
                    lines.append(
                        f"  - Reason(s): {'; '.join(ev['reasons'])}"
                    )

            return "\n".join(lines)

        query = user_prompt.strip()

        normalized_query = re.sub(
            r"[^\w\s]", "", query.casefold()
        )
        normalized_query = re.sub(
            r"\s+", " ", normalized_query
        ).strip()

        if normalized_query in {
            "hi", "hello", "hey", "good morning", "good evening"
        }:
            return (
                "Hello! I'm BankAI, running in offline demo mode. "
                "How can I help with your banking questions?"
            )

        if normalized_query in {
            "thanks", "thank you", "thank you so much", "thanks a lot"
        }:
            return "You're welcome. I'm glad I could help."

        if normalized_query in {
            "how are you", "how are you doing"
        }:
            return (
                "I'm doing well, thank you. "
                "I'm ready to help with your banking questions."
            )

        if normalized_query in {
            "what can you do", "what can you help me with"
        }:
            return (
                "I'm BankAI, running in offline demo mode with deterministic "
                "local responses. I can check balances, review transactions, "
                "look into suspicious or declined payments, and assess "
                "loan eligibility using the simulated banking data."
            )

        return (
            "I am **BankAI**, running in offline demo mode with deterministic "
            "local responses. I can help you:\n"
            "- Check your account balances\n"
            "- View recent transactions (UPI, NEFT, IMPS, Card)\n"
            "- Detect suspicious or potentially fraudulent activity\n"
            "- Explain why a transaction was declined\n"
            "- Check your eligibility for personal, auto, or home loans"
        )


def get_llm_provider() -> BaseLLMProvider:
    """Return the configured LLM provider."""

    load_dotenv()

    provider_name = os.getenv(
        "LLM_PROVIDER", "gemini"
    ).strip().lower()

    if provider_name == "local":
        return LocalFallbackProvider()

    if provider_name == "gemini":
        return GeminiProvider()

    raise LLMError(
        f"Unsupported LLM_PROVIDER '{provider_name}'. "
        "Supported values are 'gemini' and 'local'."
    )
