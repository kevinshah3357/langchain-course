import asyncio
import logging
import time
from typing import Literal

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableBranch,
    RunnableConfig,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_openai import AzureChatOpenAI
from pydantic import BaseModel, Field

load_dotenv(override=True)

# 1. Production Structured Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("support-triage")


# 2. Strict Output Contract (Pydantic Schema)
# Downstream APIs, databases, and UIs consume this guaranteed structure—never raw text.
class TicketTriageResult(BaseModel):
    category: Literal["billing", "shipping", "defective_item", "account", "other"] = Field(
        description="Primary issue category for queue routing."
    )
    urgency: Literal["low", "medium", "high", "critical"] = Field(
        description="SLA priority level based on customer impact and tier."
    )
    sentiment: Literal["positive", "neutral", "frustrated", "angry"] = Field(
        description="Detected emotional tone of the customer."
    )
    requires_human_escalation: bool = Field(
        description="True if policy forbids auto-resolution, legal/chargeback threats exist, or defect exceeds auto-refund limits."
    )
    escalation_reason: str | None = Field(
        default=None,
        description="Specific reason for human handoff if requires_human_escalation is True; otherwise null.",
    )
    draft_customer_reply: str = Field(
        description="Polite, policy-compliant response ready to send to the customer."
    )
    internal_next_steps: list[str] = Field(
        description="Actionable checklist items for the support system or agent."
    )


# 3. Simulated Async External Data Sources (DB + Knowledge Base)
async def fetch_customer_profile(payload: dict) -> dict:
    """Simulates an async database/CRM lookup for customer metadata."""
    await asyncio.sleep(0.15)  # Simulated network latency
    mock_db = {
        "CUST-88": {"tier": "VIP", "lifetime_spend_inr": 148000, "past_refunds": 0},
        "CUST-19": {"tier": "STANDARD", "lifetime_spend_inr": 4200, "past_refunds": 3},
    }
    return mock_db.get(
        payload["customer_id"],
        {"tier": "STANDARD", "lifetime_spend_inr": 0, "past_refunds": 0},
    )


async def fetch_relevant_policy(payload: dict) -> str:
    """Simulates an async vector-search / policy lookup based on ticket text."""
    await asyncio.sleep(0.15)  # Simulated retrieval latency
    text = payload["message"].lower()
    if "damaged" in text or "broken" in text or "defective" in text:
        return (
            "POLICY [DEFECTS]: Items reported damaged within 7 days qualify for free instant "
            "replacement. Refunds above ₹10,000 or accounts with >2 prior refunds require manual supervisor approval."
        )
    if "chargeback" in text or "double" in text or "charged" in text:
        return (
            "POLICY [BILLING]: Duplicate charges are refunded automatically within 3-5 business days. "
            "Any mention of bank chargeback or legal dispute MUST be escalated immediately to Tier-2 Billing."
        )
    return (
        "POLICY [GENERAL]: Standard delivery takes 3-5 business days. Delays beyond 7 days qualify "
        "for a ₹200 courtesy wallet credit."
    )


# 4. Data Transformation Step
def merge_enriched_context(data: dict) -> dict:
    """Flattens parallel outputs into clean prompt input variables."""
    ticket = data["ticket"]
    customer = data["customer"]
    return {
        "ticket_id": ticket["ticket_id"],
        "message": ticket["message"],
        "customer_tier": customer["tier"],
        "lifetime_spend_inr": customer["lifetime_spend_inr"],
        "past_refunds": customer["past_refunds"],
        "policy": data["policy"],
    }


# 5. Specialized Prompts (System Guardrails + Context Injection)
priority_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a Senior Customer Resolution Specialist handling HIGH-PRIORITY or VIP cases.\n"
            "Strictly enforce company policy below. Never promise unauthorized refunds.\n"
            "Acknowledge the customer's priority status empathetically and concisely.\n\n"
            "COMPANY POLICY:\n{policy}",
        ),
        (
            "human",
            "Ticket ID: {ticket_id}\n"
            "Customer Tier: {customer_tier} | Lifetime Spend: ₹{lifetime_spend_inr} | Prior Refunds: {past_refunds}\n"
            "Customer Message: {message}",
        ),
    ]
)

standard_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a Customer Support Triage Assistant.\n"
            "Classify the ticket accurately and draft a clear, helpful reply grounded strictly in the policy below.\n\n"
            "COMPANY POLICY:\n{policy}",
        ),
        (
            "human",
            "Ticket ID: {ticket_id}\n"
            "Customer Tier: {customer_tier} | Prior Refunds: {past_refunds}\n"
            "Customer Message: {message}",
        ),
    ]
)


# 6. Build the Resilient, Production-Grade Chain
def build_triage_chain():
    # Primary deployment
    primary_llm = AzureChatOpenAI(
        azure_deployment="gpt-4.1",
        temperature=0,
        timeout=20.0,
        max_retries=0,  # Disabled here so LCEL's retry/fallback wrapper controls behavior
    )

    # Secondary fallback deployment (in production, point to a backup deployment/region e.g. "gpt-4.1-mini")
    fallback_llm = AzureChatOpenAI(
        azure_deployment="gpt-4.1",
        temperature=0,
        timeout=30.0,
        max_retries=0,
    )

    # Enforce Pydantic structured output on both models
    structured_primary = primary_llm.with_structured_output(TicketTriageResult)
    structured_fallback = fallback_llm.with_structured_output(TicketTriageResult)

    # Wrap with exponential backoff retries + automatic failover
    resilient_llm = structured_primary.with_retry(
        stop_after_attempt=2,
        wait_exponential_jitter=True,
    ).with_fallbacks([structured_fallback])

    # Step A: Parallel enrichment (runs DB + policy lookup concurrently)
    enrich_step = RunnableParallel(
        ticket=RunnablePassthrough(),
        customer=RunnableLambda(fetch_customer_profile),
        policy=RunnableLambda(fetch_relevant_policy),
    )

    # Step B: Conditional routing based on enriched customer & message signals
    route_and_generate = RunnableBranch(
        (
            lambda x: x["customer_tier"] == "VIP"
            or "chargeback" in x["message"].lower()
            or "damaged" in x["message"].lower(),
            priority_prompt | resilient_llm,
        ),
        standard_prompt | resilient_llm,  # Default branch
    )

    # Full end-to-end LCEL pipeline
    return enrich_step | RunnableLambda(merge_enriched_context) | route_and_generate


# 7. Async Execution (Single Request + Concurrent Batch Processing)
async def main():
    triage_chain = build_triage_chain()

    incoming_tickets = [
        {
            "ticket_id": "TKT-901",
            "customer_id": "CUST-88",
            "message": "My ₹24,000 order arrived today with a cracked screen. Need an immediate replacement!",
        },
        {
            "ticket_id": "TKT-902",
            "customer_id": "CUST-19",
            "message": "I was charged twice for my order yesterday. Fix this before I file a chargeback with my bank.",
        },
    ]

    # Observability metadata passed to tracers (LangSmith / OpenTelemetry / custom callbacks)
    run_config = RunnableConfig(
        run_name="ecommerce_ticket_triage",
        tags=["production", "azure-gpt-4.1", "support-v1"],
        metadata={"service": "support-api", "env": "prod"},
        max_concurrency=3,
    )

    logger.info("Processing %d tickets concurrently via abatch()...", len(incoming_tickets))
    start = time.perf_counter()

    # abatch() runs all tickets concurrently up to max_concurrency
    results: list[TicketTriageResult] = await triage_chain.abatch(
        incoming_tickets,
        config=run_config,
    )

    elapsed = time.perf_counter() - start
    logger.info("Completed %d tickets in %.2fs", len(results), elapsed)

    for ticket, result in zip(incoming_tickets, results):
        print(f"\n=== RESULT FOR {ticket['ticket_id']} ===")
        # Result is a true Pydantic object—ready to save to DB or return from FastAPI
        print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())