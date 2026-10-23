"""K2.4: a model call inside a tool, and one inside
SummarizationMiddleware, each give the precondition error."""
import pytest

from conftest import decl_a
from g2_support import Fake, agent, ai, conform, invoke, kinds, recorder
from nous_langchain.serialize import serialize


def _check(g, pricing, node):
    from conformance import ConformancePreconditionError
    decl = serialize(g, **decl_a())
    rec = recorder(decl, pricing)
    invoke(g, rec)
    env = rec.finalize()
    souls = [e.soul for e in kinds(env, "llm_call")]
    assert souls == ["model", node, "model"]
    with pytest.raises(ConformancePreconditionError, match=node):
        conform(decl, pricing, env)


def test_a_model_call_inside_a_tool(pricing):
    inner = Fake(model="claude-haiku-4-5", script=[ai()])
    m = Fake(model="claude-haiku-4-5", script=[ai(tools=["ask"]), ai()])
    g = agent(m, tools=("ask",),
              tool_fns={"ask": lambda q: inner.invoke(q).content})
    _check(g, pricing, "tools")
    assert inner.calls == 1


def test_a_model_call_inside_summarization(pricing):
    from langchain.agents.middleware import SummarizationMiddleware
    summ = Fake(model="claude-haiku-4-5", script=[ai("summary")])
    m = Fake(model="claude-haiku-4-5",
             script=[ai(tools=["search_docs"]), ai()])
    g = agent(m, middleware=[SummarizationMiddleware(
        summ, trigger=("messages", 3), keep=("messages", 1))])
    _check(g, pricing, "SummarizationMiddleware.before_model")
    assert summ.calls == 1
