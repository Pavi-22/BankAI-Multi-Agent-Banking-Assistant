"""Multi-agent system package for BankAI."""

from agents.banking_agent import BankingAgent
from agents.credit_agent import CreditAgent
from agents.risk_agent import RiskAgent
from agents.supervisor_agent import SupervisorAgent

__all__ = ["BankingAgent", "CreditAgent", "RiskAgent", "SupervisorAgent"]
