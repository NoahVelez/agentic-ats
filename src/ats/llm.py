"""Shared asynchronous LLM client for all ATS agents."""

from __future__ import annotations

from typing import Protocol

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from ats.config import Settings, get_settings


def extract_json_text(response: str) -> str:
    """Return the JSON object text inside an LLM response.

    Claude has no JSON mode on this code path, so a reply may wrap the object
    in a Markdown fence or add a sentence before it. Returns the stripped
    response unchanged when no enclosing ``{...}`` is found.
    """
    cleaned = response.strip()

    if cleaned.startswith("{") and cleaned.endswith("}"):
        return cleaned

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end <= start:
        return cleaned

    return cleaned[start : end + 1]


class LLMClient(Protocol):
    """Interface used by ATS agents."""

    async def complete(self, system: str, user: str) -> str:
        """Return the model's raw text response."""
        ...


class OpenAICompatibleClient:
    """Async client for OpenAI and OpenAI-compatible providers such as Groq."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str | None = None,
    ) -> None:
        self.model = model
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        # Token counts let RUN_TOKEN_BUDGET apply to these providers too. There is
        # no price table for them, so cost_usd stays 0.0.
        self.tokens_in = 0
        self.tokens_out = 0
        self.cost_usd = 0.0

    async def complete(self, system: str, user: str) -> str:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
        )

        usage = getattr(response, "usage", None)
        if usage is not None:
            self.tokens_in += getattr(usage, "prompt_tokens", 0) or 0
            self.tokens_out += getattr(usage, "completion_tokens", 0) or 0

        return response.choices[0].message.content or ""


# USD per million tokens: (input, output), Anthropic first-party rates.
# Claude Haiku 5.5 bills prompts over 100K input tokens at a higher rate.
CLAUDE_PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-4-6": (3.00, 15.00),
}
CLAUDE_LONG_PROMPT_PRICES_PER_MTOK: dict[str, tuple[int, float, float]] = {
    "claude-haiku-5-5": (100_000, 0.50, 2.50),
}


def estimate_claude_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """Return the USD cost of one Claude request, or 0.0 for unpriced models."""
    prices = CLAUDE_PRICES_PER_MTOK.get(model)

    if prices is None:
        return 0.0

    input_price, output_price = prices
    long_prompt = CLAUDE_LONG_PROMPT_PRICES_PER_MTOK.get(model)

    if long_prompt is not None and tokens_in > long_prompt[0]:
        _, input_price, output_price = long_prompt

    return (tokens_in * input_price + tokens_out * output_price) / 1_000_000


class AnthropicClient:
    """Async client for Anthropic Claude models.

    Token usage is accumulated across calls in ``tokens_in`` / ``tokens_out``,
    with the estimated price in ``cost_usd``, so a screening run can report
    what it consumed.
    """

    # Current Claude models think adaptively by default and thinking tokens
    # count toward max_tokens, so leave enough room for the JSON answer.
    MAX_TOKENS = 16000

    def __init__(self, model: str, api_key: str) -> None:
        self.model = model
        self.client = AsyncAnthropic(api_key=api_key)
        self.tokens_in = 0
        self.tokens_out = 0
        self.cost_usd = 0.0

    async def complete(self, system: str, user: str) -> str:
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=self.MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
        )

        usage = getattr(response, "usage", None)
        if usage is not None:
            call_in = usage.input_tokens or 0
            call_out = usage.output_tokens or 0
            self.tokens_in += call_in
            self.tokens_out += call_out
            self.cost_usd += estimate_claude_cost(self.model, call_in, call_out)

        if response.stop_reason == "max_tokens":
            raise ValueError(f"Claude response was truncated at max_tokens={self.MAX_TOKENS}.")

        if response.stop_reason == "refusal":
            raise ValueError("Claude declined to answer this request.")

        return "\n".join(block.text for block in response.content if block.type == "text")


class BudgetExceededError(RuntimeError):
    """Raised when a screening run has used up its token or cost budget."""


class BudgetedLLMClient:
    """Wrap an LLM client and stop the run once its token or cost budget is spent.

    ``spent_tokens`` and ``spent_cost_usd`` are what the run used before this
    client existed (for example, before a clarification pause), so the budget
    covers the whole run. The budget is checked before every call, so no new
    call starts once it is spent, and after every call, so the run stops as
    soon as a call pushes it over. Calls already in flight still finish.

    ``tokens_in``, ``tokens_out`` and ``cost_usd`` report only this client's
    usage, like the wrapped client, so callers can add them to the run once.
    """

    def __init__(
        self,
        inner: LLMClient,
        *,
        token_budget: int,
        cost_budget_usd: float,
        spent_tokens: int = 0,
        spent_cost_usd: float = 0.0,
    ) -> None:
        self.inner = inner
        self.token_budget = token_budget
        self.cost_budget_usd = cost_budget_usd
        self.spent_tokens = spent_tokens
        self.spent_cost_usd = spent_cost_usd

    @property
    def tokens_in(self) -> int:
        return getattr(self.inner, "tokens_in", 0) or 0

    @property
    def tokens_out(self) -> int:
        return getattr(self.inner, "tokens_out", 0) or 0

    @property
    def cost_usd(self) -> float:
        return float(getattr(self.inner, "cost_usd", 0.0) or 0.0)

    def check_budget(self) -> None:
        """Raise ``BudgetExceededError`` if the run has gone over either budget."""
        tokens = self.spent_tokens + self.tokens_in + self.tokens_out

        if tokens > self.token_budget:
            raise BudgetExceededError(
                f"Run stopped: token budget exceeded ({tokens:,} of {self.token_budget:,} tokens)."
            )

        cost = self.spent_cost_usd + self.cost_usd

        if cost > self.cost_budget_usd:
            raise BudgetExceededError(
                f"Run stopped: cost budget exceeded (${cost:.4f} of ${self.cost_budget_usd:.2f})."
            )

    async def complete(self, system: str, user: str) -> str:
        self.check_budget()
        response = await self.inner.complete(system, user)
        self.check_budget()
        return response


def create_llm_client(settings: Settings | None = None) -> LLMClient:
    """Create the configured application LLM client."""

    settings = settings or get_settings()

    provider = settings.llm_provider.strip().lower()
    model = settings.llm_model.strip()

    if not provider:
        raise ValueError("LLM_PROVIDER is not configured.")

    if not model:
        raise ValueError("LLM_MODEL is not configured.")

    if settings.llm_api_key is None:
        raise ValueError("LLM_API_KEY is not configured.")

    api_key = settings.llm_api_key.get_secret_value()

    if provider == "claude":
        return AnthropicClient(
            model=model,
            api_key=api_key,
        )

    if provider == "groq":
        return OpenAICompatibleClient(
            model=model,
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )

    if provider == "openai":
        return OpenAICompatibleClient(
            model=model,
            api_key=api_key,
        )

    raise ValueError(
        f"Unsupported LLM provider: {provider}. Supported providers: claude, groq, openai."
    )
