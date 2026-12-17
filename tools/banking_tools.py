"""Simulated banking APIs backed by local JSON customer data.

These functions mimic real core-banking, fraud-scoring, and loan-underwriting
microservices in Indian Rupees (₹) without connecting to external institutions.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_bank_data.json"
HIGH_VALUE_DEBIT_THRESHOLD_INR = 20000.00

_CURRENCY_AMOUNT_RE = re.compile(
    r"(?P<sign>[+-]\s*)?(?P<symbol>\$|₹)\s*(?P<num>\d[\d,]*(?:\.\d+)?)(?:\s*(?:INR|U" + r"SD)\b)?",
    flags=re.IGNORECASE,
)


def format_inr(amount: float, include_decimals: bool = True) -> str:
    """Format a numeric amount using Indian numbering grouping (e.g., ₹1,50,000.00)."""
    value = float(amount)
    sign = "-" if value < 0 else ""
    abs_val = abs(value)

    if include_decimals:
        int_part, dec_part = f"{abs_val:.2f}".split(".")
    else:
        int_part, dec_part = f"{round(abs_val):d}", ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last_three = int_part[-3:]
        remaining = int_part[:-3]
        chunks: List[str] = []
        while len(remaining) > 2:
            chunks.append(remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            chunks.append(remaining)
        grouped = ",".join(reversed(chunks)) + "," + last_three

    if include_decimals:
        return f"{sign}₹{grouped}.{dec_part}"
    return f"{sign}₹{grouped}"


def format_signed_inr(amount: float, txn_type: str = "debit", include_decimals: bool = True) -> str:
    """Format a transaction amount with explicit + (credit) or - (debit) prefix."""
    sign = "+" if txn_type == "credit" else "-"
    return f"{sign}{format_inr(abs(float(amount)), include_decimals=include_decimals)}"


def normalize_inr_text(text: str) -> str:
    """Normalize any LLM-generated currency text to Indian-grouped ₹ without trailing currency codes."""
    if not text:
        return text

    def _replace(match: re.Match[str]) -> str:
        raw_sign = (match.group("sign") or "").strip()
        raw_num = match.group("num").replace(",", "")
        try:
            value = float(raw_num)
        except ValueError:
            return match.group(0)
        has_decimals = "." in raw_num
        formatted = format_inr(value, include_decimals=has_decimals)
        return f"{raw_sign}{formatted}"

    cleaned = _CURRENCY_AMOUNT_RE.sub(_replace, text)
    # Also remove any standalone trailing "INR" immediately after a formatted ₹ amount.
    cleaned = re.sub(r"(₹[\d,]+(?:\.\d+)?)\s+INR\b", r"\1", cleaned, flags=re.IGNORECASE)
    return cleaned


def parse_txn_datetime(date_str: str) -> datetime:
    """Parse transaction timestamp in DD-MM-YYYY HH:MM format (with ISO fallback)."""
    for fmt in ("%d-%m-%Y %H:%M", "%d-%m-%Y", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(date_str.strip(), fmt)
        except ValueError:
            continue
    return datetime.min


def _load_bank_data() -> Dict[str, Any]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Simulated bank data file not found at {DATA_PATH}")
    with DATA_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def _get_customer(customer_id: str) -> Dict[str, Any]:
    data = _load_bank_data()
    customers = data.get("customers", {})
    if customer_id not in customers:
        raise ValueError(f"Customer '{customer_id}' was not found in the banking database.")
    return customers[customer_id]


def list_customers() -> List[Dict[str, str]]:
    """Return all available simulated customers for profile selection."""
    data = _load_bank_data()
    customers = data.get("customers", {})
    return [
        {
            "customer_id": cid,
            "name": info.get("name", cid),
            "city": info.get("city", ""),
        }
        for cid, info in customers.items()
    ]


def get_account_balance(customer_id: str) -> Dict[str, Any]:
    """Simulated API: Retrieve account balances for a customer in INR."""
    customer = _get_customer(customer_id)
    accounts = [
        {
            **acc,
            "formatted_balance": format_inr(acc.get("balance", 0.0)),
        }
        for acc in customer.get("accounts", [])
    ]
    total_balance = round(sum(acc.get("balance", 0.0) for acc in accounts), 2)
    return {
        "customer_id": customer_id,
        "customer_name": customer.get("name"),
        "accounts": accounts,
        "total_balance": total_balance,
        "formatted_total_balance": format_inr(total_balance),
        "currency": "INR",
    }


def get_recent_transactions(customer_id: str, limit: int = 8) -> Dict[str, Any]:
    """Simulated API: Retrieve recent transactions ordered newest first."""
    customer = _get_customer(customer_id)
    transactions = sorted(
        customer.get("transactions", []),
        key=lambda t: parse_txn_datetime(t.get("date", "")),
        reverse=True,
    )
    enriched = [
        {
            **t,
            "formatted_amount": format_inr(t.get("amount", 0.0)),
            "formatted_signed_amount": format_signed_inr(
                t.get("amount", 0.0), t.get("type", "debit")
            ),
        }
        for t in transactions[:limit]
    ]
    return {
        "customer_id": customer_id,
        "customer_name": customer.get("name"),
        "currency": "INR",
        "total_available": len(transactions),
        "transactions": enriched,
    }


def detect_suspicious_transactions(customer_id: str) -> Dict[str, Any]:
    """Simulated API: Run rule-based fraud detection across customer transactions."""
    customer = _get_customer(customer_id)
    transactions = sorted(
        customer.get("transactions", []),
        key=lambda t: parse_txn_datetime(t.get("date", "")),
        reverse=True,
    )

    known_locations = [
        t["location"]
        for t in transactions
        if "Unknown" not in t.get("location", "") and t.get("status") == "completed"
    ]
    home_location = (
        customer.get("city")
        or (Counter(known_locations).most_common(1)[0][0] if known_locations else None)
    )

    flagged: List[Dict[str, Any]] = []
    high_risk_categories = {"Digital Currency", "Digital Goods", "High-Value Retail"}

    for idx, txn in enumerate(transactions):
        if txn.get("type") != "debit":
            continue

        reasons: List[str] = []
        risk_score = 0

        amount = float(txn.get("amount", 0.0))
        location = txn.get("location", "")
        category = txn.get("category", "")
        channel = txn.get("channel", "")
        txn_dt = parse_txn_datetime(txn.get("date", ""))

        if home_location and location != home_location:
            reasons.append(f"Unusual location '{location}' differs from typical location '{home_location}'")
            risk_score += 35

        if txn_dt != datetime.min and 0 <= txn_dt.hour < 5:
            reasons.append(f"Late-night transaction time ({txn_dt.strftime('%H:%M')})")
            risk_score += 20

        if amount >= HIGH_VALUE_DEBIT_THRESHOLD_INR:
            reasons.append(
                f"High-value debit ({format_inr(amount)} >= "
                f"{format_inr(HIGH_VALUE_DEBIT_THRESHOLD_INR)} threshold)"
            )
            risk_score += 25

        if category in high_risk_categories:
            reasons.append(f"Elevated-risk category ({category})")
            risk_score += 15

        if "VPN" in location or "Card-Not-Present" in channel:
            reasons.append(f"Higher-risk channel/origin ({channel}, {location})")
            risk_score += 10

        # Check for rapid duplicate transactions within 15 minutes.
        for other_idx, other in enumerate(transactions):
            if idx == other_idx:
                continue
            if (
                other.get("merchant") == txn.get("merchant")
                and float(other.get("amount", 0.0)) == amount
            ):
                other_dt = parse_txn_datetime(other.get("date", ""))
                if txn_dt != datetime.min and other_dt != datetime.min:
                    if abs((txn_dt - other_dt).total_seconds()) <= 900:
                        reasons.append("Rapid repeat transaction to same merchant within 15 minutes")
                        risk_score += 30
                        break

        if risk_score >= 45:
            risk_level = "High" if risk_score >= 70 else "Medium"
            flagged.append(
                {
                    "transaction": {
                        **txn,
                        "formatted_amount": format_inr(amount),
                    },
                    "formatted_amount": format_inr(amount),
                    "risk_score": min(risk_score, 100),
                    "risk_level": risk_level,
                    "reasons": reasons,
                }
            )

    return {
        "customer_id": customer_id,
        "customer_name": customer.get("name"),
        "currency": "INR",
        "home_location": home_location,
        "total_checked": len(transactions),
        "suspicious_transactions": flagged,
    }


def get_declined_transactions(customer_id: str) -> Dict[str, Any]:
    """Simulated API: Fetch declined transactions with decline codes and account context."""
    customer = _get_customer(customer_id)
    transactions = sorted(
        customer.get("transactions", []),
        key=lambda t: parse_txn_datetime(t.get("date", "")),
        reverse=True,
    )
    declined = [
        {
            **t,
            "formatted_amount": format_inr(t.get("amount", 0.0)),
        }
        for t in transactions
        if t.get("status") == "declined"
    ]
    accounts = customer.get("accounts", [])
    primary_accounts = [
        a for a in accounts
        if a.get("account_type") in {"Salary Account", "Savings Account", "Current Account", "Checking"}
    ]
    primary_balance = (
        primary_accounts[0]["balance"]
        if primary_accounts
        else (accounts[0]["balance"] if accounts else 0.0)
    )
    daily_limit = float(customer.get("daily_card_limit", 50000.00))

    return {
        "customer_id": customer_id,
        "customer_name": customer.get("name"),
        "currency": "INR",
        "daily_card_limit": daily_limit,
        "formatted_daily_card_limit": format_inr(daily_limit),
        "primary_account_balance": primary_balance,
        "formatted_primary_account_balance": format_inr(primary_balance),
        "declined_transactions": declined,
    }


def check_loan_eligibility(
    customer_id: str,
    requested_loan_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Simulated API: Evaluate customer eligibility across available INR loan products."""
    data = _load_bank_data()
    customer = _get_customer(customer_id)
    profile = customer.get("credit_profile", {})
    loan_products = data.get("loan_products", {})

    credit_score = int(profile.get("credit_score", 0))
    annual_income = float(profile.get("annual_income", 0.0))
    monthly_income = float(profile.get("monthly_income", 0.0))
    monthly_debt = float(profile.get("monthly_debt_obligations", 0.0))
    dti_ratio = round(monthly_debt / monthly_income, 4) if monthly_income > 0 else 1.0

    enriched_existing_loans = [
        {
            **loan,
            "formatted_remaining_balance": format_inr(loan.get("remaining_balance", 0.0)),
            "formatted_monthly_payment": format_inr(loan.get("monthly_payment", 0.0)),
        }
        for loan in profile.get("existing_loans", [])
    ]
    enriched_profile = {
        **profile,
        "formatted_annual_income": format_inr(annual_income),
        "formatted_monthly_income": format_inr(monthly_income),
        "formatted_monthly_debt_obligations": format_inr(monthly_debt),
        "existing_loans": enriched_existing_loans,
    }

    products_to_check = loan_products
    if requested_loan_type and requested_loan_type in loan_products:
        products_to_check = {requested_loan_type: loan_products[requested_loan_type]}

    evaluations: List[Dict[str, Any]] = []
    for product_key, rules in products_to_check.items():
        reasons: List[str] = []
        if credit_score < rules["min_credit_score"]:
            reasons.append(
                f"CIBIL / Credit score {credit_score} is below minimum {rules['min_credit_score']}"
            )
        if dti_ratio > rules["max_dti_ratio"]:
            reasons.append(
                f"Debt-to-income ratio {dti_ratio * 100:.1f}% exceeds maximum {rules['max_dti_ratio'] * 100:.1f}%"
            )
        if annual_income < rules["min_annual_income"]:
            reasons.append(
                f"Annual income {format_inr(annual_income)} is below minimum {format_inr(rules['min_annual_income'])}"
            )

        eligible = len(reasons) == 0
        estimated_max = round(annual_income * rules["max_amount_multiplier"], 2) if eligible else 0.0

        evaluations.append(
            {
                "product_key": product_key,
                "loan_name": rules["name"],
                "eligible": eligible,
                "estimated_max_amount": estimated_max,
                "formatted_estimated_max_amount": format_inr(estimated_max),
                "base_apr": rules["base_apr"],
                "min_credit_score": rules["min_credit_score"],
                "max_dti_percentage": round(rules["max_dti_ratio"] * 100, 1),
                "reasons": reasons if reasons else ["Meets all credit score, income, and DTI requirements."],
            }
        )

    return {
        "customer_id": customer_id,
        "customer_name": customer.get("name"),
        "currency": "INR",
        "credit_profile": enriched_profile,
        "dti_ratio": dti_ratio,
        "dti_percentage": round(dti_ratio * 100, 1),
        "evaluations": evaluations,
    }
