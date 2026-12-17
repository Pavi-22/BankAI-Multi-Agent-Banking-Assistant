"""BankAI – An Explainable Multi-Agent Indian Banking Assistant (Streamlit UI)."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import streamlit as st
import streamlit.components.v1 as components

from agents.supervisor_agent import SupervisorAgent
from llm.client import LLMError, get_llm_provider
from tools.banking_tools import (
    list_customers,
    get_account_balance,
    get_recent_transactions,
    detect_suspicious_transactions,
    get_declined_transactions,
    check_loan_eligibility,
)


st.set_page_config(
    page_title="BankAI – Indian Digital Banking Assistant",
    page_icon="🏦",
    layout="centered",
    initial_sidebar_state="collapsed",
)



CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

/* App canvas and typography */
.stApp {
    background: linear-gradient(180deg, #EEF4FB 0%, #F7FAFE 45%, #F2F6FC 100%);
    color: #0A2540;
    font-family: "DM Sans", sans-serif;
}

.block-container {
    max-width: 960px;
    padding: 3.5rem 1.25rem 5.5rem !important;
    margin-top: 0 !important;
}

/* Premium BankAI header */
.bankai-header {
    background: linear-gradient(135deg, #071D36 0%, #0A2540 52%, #154273 100%);
    color: #FFFFFF;
    padding: 1.35rem 1.55rem;
    border-radius: 14px;
    border: 1px solid rgba(255, 255, 255, 0.12);
    box-shadow: 0 10px 28px rgba(10, 37, 64, 0.18);
    margin-bottom: 0.95rem;
}

.bankai-header-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 0.85rem;
}

.bankai-brand {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}

.bankai-logo {
    width: 46px;
    height: 46px;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.18), rgba(147, 197, 253, 0.16));
    border: 1px solid rgba(255, 255, 255, 0.24);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.bankai-logo-symbol {
    color: #FFFFFF;
    font-family: "DM Sans", sans-serif;
    font-size: 30px;
    font-weight: 700;
    line-height: 1;
}

.bankai-title {
    margin: 0;
    font-family: "Space Grotesk", sans-serif;
    font-size: 1.48rem;
    font-weight: 700;
    letter-spacing: 0;
    color: #FFFFFF;
    line-height: 1.2;
}

.bankai-subtitle {
    margin: 0.25rem 0 0 0;
    font-size: 0.88rem;
    color: #CFE0F5;
    line-height: 1.35;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    background-color: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: #FFFFFF;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    white-space: nowrap;
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}

.status-dot-online {
    background-color: #22C55E;
    box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.28);
}

.status-dot-warn {
    background-color: #F59E0B;
    box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.28);
}

/* Customer welcome card */
.customer-card {
    background-color: #FFFFFF;
    border: 1px solid #D6E3F3;
    border-radius: 14px;
    padding: 0.85rem 1.1rem;
    box-shadow: 0 3px 10px rgba(10, 37, 64, 0.05);
    margin-bottom: 0.75rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
}

.customer-greeting {
    font-size: 1.04rem;
    font-weight: 700;
    color: #0A2540;
    margin: 0;
}

.customer-meta {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.45rem;
}

.customer-chip {
    display: inline-flex;
    align-items: center;
    background-color: #EDF4FC;
    color: #123B66;
    border: 1px solid #C9DBF0;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
}

/* Suggestion cards */
.suggestions-title {
    font-size: 0.82rem;
    font-weight: 600;
    color: #365273;
    margin: 0.35rem 0 0.45rem 0;
    letter-spacing: 0.01em;
}

div.stButton > button {
    background: #FFFFFF;
    color: #0A2540;
    border: 1px solid #CBD9EC;
    border-radius: 10px;
    font-size: 0.83rem;
    font-weight: 600;
    padding: 0.65rem 0.9rem;
    transition: background-color 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
    width: 100%;
    text-align: left;
    box-shadow: 0 2px 7px rgba(10, 37, 64, 0.05);
    min-height: 44px;
}

div.stButton > button:hover {
    background: #F1F7FE;
    color: #0A2540;
    border-color: #8FB2D8;
    box-shadow: 0 4px 11px rgba(10, 37, 64, 0.09);
}

.st-key-suggestions div.stButton > button {
    height: 84px;
    min-height: 84px;
    padding: 0.7rem 0.65rem;
    text-align: center;
    line-height: 1.35;
}

.st-key-suggestions [data-testid="stHorizontalBlock"] {
    display: grid !important;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.55rem;
}

.st-key-suggestions [data-testid="stColumn"] {
    width: auto !important;
    min-width: 0 !important;
    flex: none !important;
}

.st-key-suggestions div.stButton > button p {
    margin: 0;
}

/* Chat message bubbles */
[data-testid="stChatMessage"] {
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.85rem;
}

/* User messages: RIGHT-aligned navy-blue chat bubble */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, #0A2540 0%, #164270 100%);
    color: #FFFFFF;
    border: 1px solid #0A2540;
    border-radius: 18px 18px 4px 18px;
    box-shadow: 0 5px 14px rgba(10, 37, 64, 0.18);
    flex-direction: row-reverse;
    margin-left: auto;
    margin-right: 0;
    width: fit-content;
    max-width: 76%;
    gap: 0.7rem;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    width: auto;
    flex: 0 1 auto;
    min-width: 0;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) li,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) span {
    color: #FFFFFF !important;
    font-size: 0.94rem;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageAvatarUser"] {
    background-color: #FFFFFF;
    color: #0A2540;
    border: 1px solid #D7E3F4;
}

/* Assistant messages: LEFT-aligned crisp white banking bubble */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background-color: #FFFFFF;
    color: #0A2540;
    border: 1px solid #D5E3F3;
    border-radius: 18px 18px 18px 4px;
    box-shadow: 0 4px 16px rgba(10, 37, 64, 0.07);
    margin-right: auto;
    margin-left: 0;
    width: 100%;
    max-width: 88%;
    gap: 0.8rem;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] li {
    font-size: 0.94rem;
    line-height: 1.55;
    color: #132A46;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) strong {
    color: #0A2540;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageAvatarAssistant"] {
    background: linear-gradient(135deg, #0A2540 0%, #1E4E8C 100%);
    color: #FFFFFF;
}

/* Responsive bubble widths */
@media (max-width: 640px) {
    .block-container {
        padding: 0.8rem 0.8rem 5rem;
    }
    .bankai-header {
        padding: 1rem;
    }
    .bankai-title {
        font-size: 1.3rem;
    }
    .st-key-suggestions [data-testid="stHorizontalBlock"] {
        grid-template-columns: repeat(6, minmax(0, 1fr));
    }
    .st-key-suggestions [data-testid="stColumn"] {
        grid-column: span 2;
    }
    .st-key-suggestions [data-testid="stColumn"]:last-child {
        grid-column: 3 / span 2;
    }
    .st-key-suggestions div.stButton > button {
        height: 88px;
        min-height: 88px;
        padding: 0.55rem 0.35rem;
        font-size: 0.68rem;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        max-width: 90%;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        max-width: 97%;
    }
}

/* Expander styling */
[data-testid="stExpander"] {
    border: 1px solid #D7E4F3;
    border-radius: 12px;
    background-color: #F7FAFE;
    margin-top: 0.55rem;
}

/* Numbered vertical timeline inside View Agent Execution Flow */
.trace-timeline {
    position: relative;
    margin: 0.45rem 0 0.25rem 0.95rem;
    padding-left: 1.45rem;
    border-left: 2px solid #2A5D9A;
}

.trace-step {
    position: relative;
    background-color: #FFFFFF;
    border: 1px solid #DCE7F5;
    border-radius: 11px;
    padding: 0.72rem 0.95rem;
    margin-bottom: 0.72rem;
    box-shadow: 0 2px 6px rgba(10, 37, 64, 0.04);
}

.trace-step:last-child {
    margin-bottom: 0.15rem;
}

.trace-num-badge {
    position: absolute;
    left: -2.22rem;
    top: 0.72rem;
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: linear-gradient(135deg, #0A2540 0%, #1E4E8C 100%);
    color: #FFFFFF;
    font-size: 0.72rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 2px solid #F7FAFE;
    box-shadow: 0 0 0 1px #2A5D9A;
}

.trace-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 0.32rem;
}

.trace-stage {
    font-weight: 700;
    font-size: 0.86rem;
    color: #0A2540;
}

.trace-meta {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.73rem;
    color: #4A6583;
}

.trace-duration {
    background-color: #EBF3FC;
    color: #144070;
    font-weight: 600;
    padding: 0.08rem 0.42rem;
    border-radius: 999px;
    border: 1px solid #CFE0F4;
}

.trace-actor {
    display: inline-block;
    background-color: #E8F0FA;
    color: #0A2540;
    font-weight: 600;
    font-size: 0.73rem;
    padding: 0.12rem 0.5rem;
    border-radius: 6px;
    margin-right: 0.42rem;
}

.trace-desc {
    font-size: 0.85rem;
    color: #1F354D;
    line-height: 1.45;
}

.trace-details {
    margin-top: 0.42rem;
    font-size: 0.75rem;
    color: #355070;
    background-color: #F4F8FD;
    border: 1px solid #E1EAF6;
    border-radius: 7px;
    padding: 0.35rem 0.55rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    word-break: break-word;
}

/* Agent tag above assistant message */
.agent-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    background-color: #EBF3FC;
    color: #0A2540;
    border: 1px solid #C6D9F0;
    font-size: 0.73rem;
    font-weight: 700;
    padding: 0.18rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.35rem;
}

/* Chat input area styling */
[data-testid="stChatInput"] {
    border: 1.5px solid #C5D7EE !important;
    border-radius: 14px !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 4px 16px rgba(10, 37, 64, 0.08) !important;
}

[data-testid="stChatInput"]:focus-within {
    border-color: #0A2540 !important;
    box-shadow: 0 4px 18px rgba(10, 37, 64, 0.15) !important;
}

[data-testid="stChatInputSubmitButton"] {
    background-color: #0A2540 !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
}

[data-testid="stChatInputSubmitButton"]:hover {
    background-color: #164475 !important;
}

/* Instagram-style animated typing bubble */
.typing-row {
    display: flex;
    align-items: center;
    gap: 9px;
    margin: 0.5rem 0 1rem 0;
}

.typing-bubble {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 13px 17px;
    background: #FFFFFF;
    border: 1px solid #D5E3F3;
    border-radius: 18px 18px 18px 4px;
    box-shadow: 0 4px 12px rgba(10, 37, 64, 0.07);
}

.typing-dot {
    width: 8px;
    height: 8px;
    background: #3976B9;
    border-radius: 50%;
    animation: typingWave 1.2s infinite ease-in-out;
}

.typing-dot:nth-child(1) {
    animation-delay: 0s;
}

.typing-dot:nth-child(2) {
    animation-delay: 0.15s;
}

.typing-dot:nth-child(3) {
    animation-delay: 0.30s;
}

@keyframes typingWave {
    0%, 60%, 100% {
        transform: translateY(0);
        opacity: 0.55;
    }
    30% {
        transform: translateY(-7px);
        opacity: 1;
    }
}

.typing-label {
    color: #71839A;
    font-size: 0.76rem;
    font-weight: 500;
}
</style>
"""



BANKAI_LOGO_SVG = (
    '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M12 2L3 6.5V8.5H21V6.5L12 2Z" fill="#FFFFFF"/>'
    '<path d="M5 10V17H7.5V10H5ZM10.75 10V17H13.25V10H10.75ZM16.5 10V17H19V10H16.5Z" fill="#DCEBFF"/>'
    '<path d="M3 18.5V20.5H21V18.5H3Z" fill="#93C5FD"/>'
    "</svg>"
)

SUGGESTED_QUERIES = [
    "What is my current account balance?",
    "Show my recent transactions.",
    "Are there any suspicious transactions?",
    "Am I eligible for a personal or home loan?",
    "Why was my transaction declined?",
]


def _render_typing_indicator() -> None:
    """Display an animated three-dot typing bubble."""
    st.html("""
        <div class="typing-row">
            <div class="typing-bubble">
                <span class="typing-dot"></span>
                <span class="typing-dot"></span>
                <span class="typing-dot"></span>
            </div>
            <span class="typing-label">BankAI is typing...</span>
        </div>
    """)


def _format_detail_value(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) if value else "None"
    return str(value)


def _render_execution_trace(trace_steps: List[Dict[str, Any]]) -> None:
    """Render actual backend execution steps as a numbered vertical timeline."""
    if not trace_steps:
        st.info("No execution steps were recorded for this message.")
        return

    step_blocks: List[str] = []
    for step in trace_steps:
        step_num = html.escape(str(step.get("step_number", "")))
        stage = html.escape(str(step.get("stage", "")))
        actor = html.escape(str(step.get("actor", "")))
        desc = html.escape(str(step.get("description", "")))
        ts = html.escape(str(step.get("timestamp", "")))
        elapsed = html.escape(str(step.get("elapsed_ms", 0)))
        details = step.get("details") or {}

        details_html = ""
        if details:
            formatted_pairs = " | ".join(
                f"{html.escape(str(k))}: {html.escape(_format_detail_value(v))}"
                for k, v in details.items()
            )
            details_html = f'<div class="trace-details">{formatted_pairs}</div>'

        ts_html = f"<span>{ts}</span>" if ts else ""
        step_blocks.append(
            "".join(
                [
                    '<div class="trace-step">',
                    f'<div class="trace-num-badge">{step_num}</div>',
                    '<div class="trace-top">',
                    f'<span class="trace-stage">{stage}</span>',
                    f'<span class="trace-meta">{ts_html}<span class="trace-duration">+{elapsed} ms</span></span>',
                    "</div>",
                    '<div class="trace-desc">',
                    f'<span class="trace-actor">{actor}</span>{desc}',
                    "</div>",
                    details_html,
                    "</div>",
                ]
            )
        )

    timeline_html = f'<div class="trace-timeline">{"".join(step_blocks)}</div>'
    st.html(timeline_html)


def _scroll_to_latest_response(message_count: int) -> None:
    """Scroll the parent Streamlit viewport smoothly to the newest chat response."""
    components.html(
        f"""
        <!-- scroll-trigger-{message_count} -->
        <script>
        (function() {{
            function scrollToLatest() {{
                const doc = window.parent.document;
                const messages = doc.querySelectorAll('[data-testid="stChatMessage"]');
                if (messages.length > 0) {{
                    const latest = messages[messages.length - 1];
                    latest.scrollIntoView({{ behavior: "smooth", block: "end" }});
                }}
                const mainSection =
                    doc.querySelector('section[data-testid="stMain"]') ||
                    doc.querySelector('[data-testid="stAppViewContainer"]');
                if (mainSection) {{
                    mainSection.scrollTo({{ top: mainSection.scrollHeight, behavior: "smooth" }});
                }}
            }}
            window.requestAnimationFrame(function() {{
                setTimeout(scrollToLatest, 120);
                setTimeout(scrollToLatest, 350);
            }});
        }})();
        </script>
        """,
        height=0,
    )


def _on_suggestion_click(suggestion: str) -> None:
    """Queue clicked suggestion and minimize the suggestion panel immediately."""
    st.session_state.pending_query = suggestion
    st.session_state.suggestions_minimized = True


def _render_suggestion_buttons(key_prefix: str) -> None:
    """Render the five suggested banking questions as clickable cards."""
    columns = st.columns(len(SUGGESTED_QUERIES), gap="small")
    for idx, (column, suggestion) in enumerate(zip(columns, SUGGESTED_QUERIES)):
        with column:
            st.button(
                suggestion,
                key=f"{key_prefix}_{idx}",
                on_click=_on_suggestion_click,
                args=(suggestion,),
            )


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Namaste! I am **BankAI**, your explainable multi-agent Indian banking assistant. "
                    "Select one of the suggested questions or type any banking query below — I can help with "
                    "**account balances**, **recent UPI & card transactions**, **suspicious activity**, "
                    "**declined payments**, or **loan eligibility**."
                ),
                "selected_agent": "Supervisor Agent",
                "trace": [],
            }
        ]
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None
    if "suggestions_minimized" not in st.session_state:
        st.session_state.suggestions_minimized = False


def _get_supervisor() -> tuple[SupervisorAgent | None, str | None, str]:
    try:
        llm = get_llm_provider()
        if llm.provider_name == "LocalFallback":
            return SupervisorAgent(llm), None, "deterministic local rules"
        return SupervisorAgent(llm), None, llm.model_name
    except LLMError as exc:
        return None, str(exc), "Configuration Needed"


def _render_dashboard(customer_id: str, customer_name: str) -> None:
    """Render a simple banking dashboard for the selected customer."""

    st.title("My Banking Dashboard")
    st.caption(f"Your banking overview, {customer_name}.")

    try:
        # Fetch data using existing simulated banking APIs
        balance_data = get_account_balance(customer_id)
        transaction_data = get_recent_transactions(customer_id, limit=1000)
        risk_data = detect_suspicious_transactions(customer_id)
        declined_data = get_declined_transactions(customer_id)
        credit_data = check_loan_eligibility(customer_id)

    except Exception as exc:
        st.error(f"Unable to load dashboard data: {exc}")
        return

    transactions = transaction_data.get("transactions", [])
    suspicious = risk_data.get("suspicious_transactions", [])
    declined = declined_data.get("declined_transactions", [])

    

    # Remove duplicate alerts using transaction details
    unique_suspicious = []
    seen_alerts = set()

    for item in suspicious:
        txn = item.get("transaction", {})

        alert_key = (
            txn.get("date"),
            txn.get("merchant"),
            txn.get("amount"),
        )

        if alert_key not in seen_alerts:
            seen_alerts.add(alert_key)
            unique_suspicious.append(item)

    suspicious = unique_suspicious

    # Credit information
    credit_profile = credit_data.get("credit_profile", {})
    credit_score = credit_profile.get("credit_score", "N/A")

    evaluations = credit_data.get("evaluations", [])
    eligible_loans = sum(
        1 for loan in evaluations if loan.get("eligible")
    )

    # Account overview
    st.subheader("Your Account Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Total Available Balance",
            balance_data.get("formatted_total_balance", "N/A"),
        )

    with col2:
        st.metric(
            "Total Transactions",
            transaction_data.get("total_available", len(transactions)),
        )

    col3, col4 = st.columns(2)

    with col3:
        st.metric("Suspicious Transactions", len(suspicious))

    with col4:
        st.metric("Declined Payments", len(declined))

    st.divider()

    # Credit overview
    st.subheader("Your Credit Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("CIBIL / Credit Score", credit_score)

    with col2:
        st.metric(
            "Eligible Loan Options",
            f"{eligible_loans} of {len(evaluations)}",
        )

    if evaluations:
        with st.expander("View loan eligibility details"):
            for loan in evaluations:
                st.markdown(f"**{loan.get('loan_name', 'Loan')}**")

                if loan.get("eligible"):
                    st.success(
                        f"Eligible · Estimated amount: "
                        f"{loan.get('formatted_estimated_max_amount', 'N/A')}"
                    )
                else:
                    st.warning("Not currently eligible")

                for reason in loan.get("reasons", []):
                    st.write(f"• {reason}")

    st.divider()

    # Recent transactions
    st.subheader("Recent Transactions")

    if transactions:
        transaction_rows = []

        for txn in transactions[:10]:
            transaction_rows.append({
                "Date": txn.get("date", "N/A"),
                "Merchant": txn.get("merchant", "Unknown"),
                "Amount": txn.get("formatted_signed_amount", "N/A"),
                "Status": str(txn.get("status", "Unknown")).title(),
                "Category": txn.get("category", "N/A"),
            })

        st.table(transaction_rows)
    else:
        st.info("No transactions available.")

    st.divider()

    # Security section
    st.subheader("Security & Payment Alerts")

    if suspicious:
        st.warning(
            f"{len(suspicious)} transaction(s) need your attention."
        )

        for item in suspicious:
            txn = item.get("transaction", {})

            with st.expander(
                f"{txn.get('merchant', 'Unknown')} · "
                f"{item.get('formatted_amount', 'N/A')} · "
                f"{item.get('risk_level', 'Review')}"
            ):
                st.write(f"**Date:** {txn.get('date', 'N/A')}")
                st.write(f"**Location:** {txn.get('location', 'N/A')}")
                st.write(
                    f"**Risk score:** {item.get('risk_score', 'N/A')}/100"
                )
                st.write("**Why it was flagged:**")

                for reason in item.get("reasons", []):
                    st.write(f"• {reason}")
    else:
        st.success("No suspicious transactions detected.")

    if declined:
        st.markdown("**Declined Payments**")

        for txn in declined[:5]:
            st.write(
                f"• {txn.get('date', 'N/A')} — "
                f"{txn.get('merchant', 'Unknown')} — "
                f"{txn.get('formatted_amount', 'N/A')}"
            )
    else:
        st.success("No declined payments found.")



def _render_intro_once() -> None:
    """Play the BankAI cinematic intro once per session."""

    if st.session_state.get("intro_shown", False):
        return

    st.session_state.intro_shown = True

    st.html("""
    <style>
        #bankai-cinematic {
            position: fixed;
            inset: 0;
            z-index: 999999;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            background: #F5EDE3;
            animation: bankai-exit 1.2s ease-in-out 6.5s forwards;
        }

        #bankai-cinematic .glow {
            position: absolute;
            width: 45vw;
            height: 45vw;
            max-width: 550px;
            max-height: 550px;
            border-radius: 50%;
            filter: blur(75px);
            opacity: 0;
        }

        #bankai-cinematic .sage-glow {
            background: #D9E5D5;
            left: -15%;
            top: -15%;
            animation: glow-in 3s ease forwards;
        }

        #bankai-cinematic .gold-glow {
            background: #EAD9B5;
            right: -15%;
            bottom: -20%;
            animation: glow-in 3s ease 0.8s forwards;
        }

        #bankai-cinematic .light-sweep {
            position: absolute;
            top: -30%;
            left: -70%;
            width: 35%;
            height: 160%;
            transform: rotate(25deg);
            background: linear-gradient(
                90deg,
                transparent,
                rgba(255,255,255,0.7),
                transparent
            );
            animation: sweep 2.2s ease-in-out 1.5s forwards;
        }

        /* Reveal the complete intro as one composition */
        #bankai-cinematic .intro-content {
            position: relative;
            z-index: 2;
            text-align: center;
            opacity: 0;
            transform: scale(0.92);
            animation: logo-reveal 1.5s ease-out 0.5s forwards;
        }

        #bankai-cinematic .logo {
            font-family: Arial, sans-serif;
            font-size: clamp(58px, 10vw, 112px);
            font-weight: 800;
            letter-spacing: 8px;
            color: #40594D;
        }

        #bankai-cinematic .logo span {
            color: #C69B55;
        }

        #bankai-cinematic .divider {
            width: 180px;
            height: 2px;
            margin: 20px auto;
            background: #C69B55;
        }

        #bankai-cinematic .tagline {
            font-family: Arial, sans-serif;
            font-size: clamp(15px, 2vw, 23px);
            letter-spacing: 1px;
            color: #52665A;
        }

        #bankai-cinematic .subline {
            margin-top: 20px;
            font-family: Arial, sans-serif;
            font-size: 14px;
            letter-spacing: 3px;
            color: #A18453;
        }

        @keyframes glow-in {
            to { opacity: 0.75; }
        }

        @keyframes sweep {
            to { left: 140%; }
        }

        @keyframes logo-reveal {
            to {
                opacity: 1;
                transform: scale(1);
            }
        }

        @keyframes bankai-exit {
            to {
                opacity: 0;
                visibility: hidden;
                pointer-events: none;
            }
        }
    </style>

    <div id="bankai-cinematic">
        <div class="glow sage-glow"></div>
        <div class="glow gold-glow"></div>
        <div class="light-sweep"></div>

        <div class="intro-content">
            <div class="logo">BANK<span>AI</span></div>
            <div class="divider"></div>
            <div class="tagline">
                Your Immediate Banking Question Solver.
            </div>
            <div class="subline">
                INTELLIGENCE. SECURITY. BANKING.
            </div>
        </div>
    </div>
    """)



def main() -> None:
    _init_session_state()

    if not st.session_state.get("intro_shown", False):
        _render_intro_once()

    st.html(CUSTOM_CSS)

    if "active_view" not in st.session_state:
        st.session_state.active_view = "Chat"

    supervisor, config_error, llm_label = _get_supervisor()
    local_mode = llm_label == "deterministic local rules"
    status_dot_class = (
        "status-dot-warn"
        if config_error or local_mode
        else "status-dot-online"
    )
    status_prefix = (
        "Setup needed"
        if config_error
        else ("Offline demo" if local_mode else "Gemini configured")
    )

    # A. Header
    st.html(
        "".join([
            '<div class="bankai-header">',
            '<div class="bankai-header-top">',
            '<div class="bankai-brand">',
            '<div class="bankai-logo"><span class="bankai-logo-symbol">₹</span></div>',
            "<div>",
            '<h1 class="bankai-title">BankAI</h1>',
            '<p class="bankai-subtitle">Explainable Multi-Agent Indian Digital Banking Assistant</p>',
            "</div>",
            "</div>",
            f'<span class="status-pill"><span class="status-dot {status_dot_class}"></span>',
            f"{status_prefix} · {html.escape(llm_label)}</span>",
            "</div>",
            "</div>",
        ])
    )

    # B. Navigation
    st.radio(
        "Navigation",
        ["Chat", "Dashboard"],
        horizontal=True,
        key="active_view",
        label_visibility="collapsed",
    )

    if config_error:
        st.warning(
            f"**LLM Configuration Needed:** {config_error}\n\n"
            "Create a `.env` file from `.env.example` and add your `GEMINI_API_KEY` "
            "(or set `LLM_PROVIDER=local` to test offline)."
        )

    # C. Customer Section
    try:
        customers = list_customers()
    except Exception as exc:
        st.error(f"Could not load simulated customer data: {exc}")
        return

    customer_by_label = {
        (
            f"{c['name']} · {c['city']} ({c['customer_id']})"
            if c.get("city")
            else f"{c['name']} ({c['customer_id']})"
        ): c
        for c in customers
    }

    col_customer, col_clear = st.columns([4, 1])

    with col_customer:
        selected_label = st.selectbox(
            "Customer Profile",
            options=list(customer_by_label.keys()),
            label_visibility="collapsed",
            key="selected_customer_label",
        )
        active_customer = customer_by_label[selected_label]
        customer_id = active_customer["customer_id"]

    with col_clear:
        if st.button("Clear Chat", key="clear_chat_btn", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_query = None
            st.session_state.suggestions_minimized = False
            st.rerun()

    customer_name = html.escape(active_customer.get("name", customer_id))
    customer_city = html.escape(active_customer.get("city", "India"))

    st.html(
        "".join([
            '<div class="customer-card">',
            f'<p class="customer-greeting">Namaste, {customer_name}</p>',
            '<div class="customer-meta">',
            f'<span class="customer-chip">ID: {html.escape(customer_id)}</span>',
            f'<span class="customer-chip">📍 {customer_city}</span>',
            "</div>",
            "</div>",
        ])
    )

    # D. Dashboard view
    if st.session_state.active_view == "Dashboard":
        _render_dashboard(
            customer_id,
            active_customer.get("name", customer_id),
        )
        st.stop()

    # E. Suggested Questions
    suggestions_slot = st.empty()

    with suggestions_slot.container():
        st.html(
            '<div class="suggestions-title">Quick Suggested Questions (5)</div>'
        )
        with st.container(key="suggestions"):
            _render_suggestion_buttons("sug")

    st.divider()

    # F. Render Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant" and message.get("trace"):
                with st.expander("View Agent Execution Flow", expanded=False):
                    _render_execution_trace(message["trace"])

    
    
    # G. Chat Input
    chat_input = st.chat_input(
        "Ask BankAI about your balance, transactions, fraud alerts or loans..."
    )

    active_query = chat_input or st.session_state.pending_query
    st.session_state.pending_query = None

    if active_query:
        # Save and immediately display the user's question
        st.session_state.messages.append({
            "role": "user",
            "content": active_query,
        })

        with st.chat_message("user"):
            st.markdown(active_query)

        # Process BankAI response with live streaming
        with st.chat_message("assistant"):
            typing_placeholder = st.empty()

            with typing_placeholder.container():
                _render_typing_indicator()

            response_placeholder = st.empty()

            def show_partial_response(partial_text: str) -> None:
                typing_placeholder.empty()
                response_placeholder.markdown(partial_text)

            if supervisor is None:
                result = {
                    "response": (
                        f"Cannot process query because the LLM provider "
                        f"is not configured: {config_error}"
                    ),
                    "selected_agent": "System",
                    "trace": [],
                }
            else:
                try:
                    # Connect Gemini's streaming callback to the UI
                    supervisor.llm.stream_callback = show_partial_response

                    result = supervisor.process_query(
                        active_query,
                        customer_id,
                    )

                except Exception as exc:
                    result = {
                        "response": f"Sorry, BankAI encountered an error: {exc}",
                        "selected_agent": "System",
                        "trace": [],
                    }

                finally:
                    # Always disconnect the callback after processing
                    supervisor.llm.stream_callback = None

            typing_placeholder.empty()

            # Fix incorrectly decoded rupee symbols
            result["response"] = (
                result["response"]
                .replace("â¹", "₹")
                .replace("â‚¹", "₹")
                .replace("Ã¢Â‚Â¹", "₹")
            )

            # Display the final, complete response
            response_placeholder.markdown(result["response"])

            # Save assistant response in chat history
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["response"],
                "selected_agent": result.get("selected_agent", "System"),
                "trace": result.get("trace", []),
            })

        st.rerun()


if __name__ == "__main__":
    main()
