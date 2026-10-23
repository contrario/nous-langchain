"""K2.1: recorded llm_call events equal the calls the fake model counts,
on shape A and on create_agent with one middleware."""
import pytest

from conftest import decl_a
from g2_support import Fake, agent, ai, conform, invoke, kinds, recorder
from nous_langchain.serialize import serialize


def _graph(middleware):
    from langchain.agents.middleware import ModelCallLimitMiddleware
    m = Fake(model="claude-haiku-4-5",
             script=[ai(tools=["search_docs"]),
                     ai(tools=["search_docs", "search_docs"]), ai()])
    mw = [ModelCallLimitMiddleware(run_limit=8)] if middleware else []
    return m, agent(m, middleware=mw)


@pytest.mark.parametrize("middleware", [False, True])
def test_count_equals_the_fake_models_count(pricing, middleware):
    m, g = _graph(middleware)
    decl = serialize(g, **decl_a())
    rec = recorder(decl, pricing)
    invoke(g, rec)
    env = rec.finalize()
    llm = kinds(env, "llm_call")
    assert m.calls == 3
    assert len(llm) == m.calls
    assert [(e.soul, e.tick) for e in llm] == [
        ("model", 0), ("model", 1), ("model", 2)]
    tools = kinds(env, "tool_call")
    assert sorted((e.soul, e.tick, e.action) for e in tools) == [
        ("model", 0, "search_docs"), ("model", 1, "search_docs"),
        ("model", 1, "search_docs")]
    assert conform(decl, pricing, env).ok is True
