"""K2.3: ModelRetryMiddleware under ModelCallLimitMiddleware(run_limit=T),
first attempt failing. The errored attempt is an llm_call with 0 tokens
and counts against T; conformance reports discharge False while
LangChain's own count stays at or under T."""
import pytest

from conftest import decl_a
from g2_support import Fake, agent, ai, conform, invoke, kinds, recorder
from nous_langchain.serialize import serialize


def _agent(limit):
    from langchain.agents.middleware import (ModelCallLimitMiddleware,
                                             ModelRetryMiddleware)
    m = Fake(model="claude-haiku-4-5",
             script=[RuntimeError("flaky"), ai(tools=["search_docs"]),
                     ai("final")])
    g = agent(m, middleware=[
        ModelCallLimitMiddleware(run_limit=limit, exit_behavior="error"),
        ModelRetryMiddleware(max_retries=2, initial_delay=0.0,
                             jitter=False)])
    return m, g


def test_an_errored_attempt_counts_against_t(pricing):
    m, g = _agent(2)
    decl = serialize(g, **decl_a(max_ticks=2))
    rec = recorder(decl, pricing)
    out = invoke(g, rec)
    assert out["messages"][-1].content == "final"
    env = rec.finalize()
    llm = kinds(env, "llm_call")
    assert m.calls == 3
    assert [(e.tick, e.input_tokens, e.output_tokens) for e in llm] == [
        (0, 0, 0), (1, 100, 10), (2, 100, 10)]
    d = conform(decl, pricing, env)
    assert d.assumption_discharge_ok is False
    assert d.ok is False


def test_langchains_own_count_is_live():
    from langchain.agents.middleware.model_call_limit import (
        ModelCallLimitExceededError,
    )
    _, g = _agent(1)
    with pytest.raises(ModelCallLimitExceededError):
        invoke(g, None)
