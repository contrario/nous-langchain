"""Fakes and helpers for the G2 kill criteria: a chat model that counts
its own calls and reports a model name, the four graph shapes, and the
path from a declaration to core's conformance verdict."""
from __future__ import annotations

import asyncio
import itertools
import operator
import threading
from typing import Annotated, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from pydantic import PrivateAttr

from conftest import core_checks
from nous_langchain.emit import emit_bytes

STAMP = "2026-10-23T00:00:00Z"
_ids = itertools.count()


class Fake(BaseChatModel):
    """Plays its script, one item per call; the last item repeats. An
    item is a factory of an AIMessage or an exception to raise."""
    model: str
    script: list
    _n: int = PrivateAttr(default=0)
    _lk: object = PrivateAttr(default_factory=threading.Lock)

    @property
    def _llm_type(self) -> str:
        return "nlc-fake"

    @property
    def calls(self) -> int:
        return self._n

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        with self._lk:
            i = self._n
            self._n += 1
        item = self.script[min(i, len(self.script) - 1)]
        if isinstance(item, BaseException):
            raise item
        return ChatResult(generations=[ChatGeneration(message=item())])


def ai(content="ok", tools=(), usage=(100, 10), args="x", details=None,
       no_usage=False):
    def make():
        calls = [{"name": n, "args": {"q": args},
                  "id": "call_%d" % next(_ids)} for n in tools]
        meta = None
        if not no_usage:
            meta = {"input_tokens": usage[0], "output_tokens": usage[1],
                    "total_tokens": usage[0] + usage[1]}
            if details is not None:
                meta["input_token_details"] = details
        return AIMessage(content=content, tool_calls=calls,
                         usage_metadata=meta)
    return make


def tool(name, fn=None):
    return StructuredTool.from_function(fn or (lambda q: q), name=name,
                                        description="t")


def agent(model, tools=("search_docs",), middleware=(), tool_fns=None):
    from langchain.agents import create_agent
    fns = tool_fns or {}
    return create_agent(model, tools=[tool(n, fns.get(n)) for n in tools],
                        middleware=list(middleware))


class _St(TypedDict):
    n: Annotated[int, operator.add]


def chain(models, calls=None):
    """Shape B: Router, Researcher, Writer in a line, one call each
    unless calls names more."""
    from langgraph.graph import END, START, StateGraph
    g = StateGraph(_St)
    names = list(models)
    calls = calls or {}

    def node(m, k):
        def f(s):
            for _ in range(k):
                m.invoke("go")
            return {"n": 1}
        return f
    for name in names:
        g.add_node(name, node(models[name], calls.get(name, 1)))
    g.add_edge(START, names[0])
    for a, b in zip(names, names[1:]):
        g.add_edge(a, b)
    g.add_edge(names[-1], END)
    return g.compile()


def cycle(writer, reviewer, rounds):
    """Shape C: Writer then Reviewer, back to Writer until rounds."""
    from langgraph.graph import END, START, StateGraph
    g = StateGraph(_St)

    def w(s):
        writer.invoke("draft")
        return {"n": 1}

    def r(s):
        reviewer.invoke("review")
        return {"n": 0}
    g.add_node("Writer", w)
    g.add_node("Reviewer", r)
    g.add_edge(START, "Writer")
    g.add_edge("Writer", "Reviewer")
    g.add_conditional_edges(
        "Reviewer", lambda s: END if s["n"] >= rounds else "Writer")
    return g.compile()


def parallel(models):
    """Every node reached from START: one superstep, run async."""
    from langgraph.graph import END, START, StateGraph
    g = StateGraph(_St)
    for name, m in models.items():
        async def f(s, m=m):
            await m.ainvoke("z")
            return {"n": 1}
        g.add_node(name, f)
        g.add_edge(START, name)
        g.add_edge(name, END)
    return g.compile()


def spec_of(decl_bytes, pricing):
    _, v, vr, spec = core_checks(emit_bytes(decl_bytes), pricing)
    assert v.ok and vr.ok
    return spec


def recorder(decl_bytes, pricing, clock=None):
    from nous_langchain.record import NousRecorder
    spec = spec_of(decl_bytes, pricing)
    return NousRecorder(decl_bytes, pricing, nous_version="g2",
                        source_sha256=spec.source_sha256,
                        smt_spec_sha256=spec.sha256(),
                        pricing_sha256=spec.pricing_sha256,
                        clock=clock or (lambda: STAMP))


def conform(decl_bytes, pricing, envelope):
    """Sign in the test (the package holds no key) and ask core."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
    )
    from conformance import verify_conformance
    from manifest import manifest_from_verify
    from nous_trace import sign_trace
    from smt_verify import verify
    spec = spec_of(decl_bytes, pricing)
    result = verify(spec)
    assert result.verdict == "proven"
    man = manifest_from_verify(result, nous_version="g2")
    signed = sign_trace(envelope, Ed25519PrivateKey.generate())
    return verify_conformance(signed, man, spec, pricing)


def invoke(graph, rec, text="hi"):
    cfg = {"callbacks": [rec]} if rec is not None else {}
    return graph.invoke({"messages": [("user", text)]}, cfg)


def ainvoke(graph, rec):
    return asyncio.run(graph.ainvoke({"n": 0}, {"callbacks": [rec]}))


def kinds(envelope, kind):
    return [e for e in envelope.events if e.kind == kind]
