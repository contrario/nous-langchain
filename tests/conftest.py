"""Shared fixtures for the G1 kill criteria.

NLC_CORE_REPO names a checkout of contrario/nous (for its pricing table);
it is required, and a missing one fails, it never skips. G0's
B_chain.nous is tests/fixtures/B_chain.nous, pinned by its sha256."""
from __future__ import annotations

import hashlib
import os
import tomllib
from datetime import date
from pathlib import Path
from typing import TypedDict

import pytest

TODAY = date(2026, 10, 23)

# __s509_ci_v1__ weekly.yml runs the suite on a langgraph past the
# declared range. The limit is lifted here, in the tests; the package
# has no switch for it. Tests of the limit itself carry range_limit.
if os.environ.get("NLC_LIFT_RANGE"):
    from nous_langchain import serialize as _serialize
    _serialize.LANGGRAPH_BELOW = (10 ** 6, 0, 0)
    _serialize.PREBUILT_BELOW = (10 ** 6, 0, 0)
B_SOULS = {
    "Router": {"mind": "gpt-5-mini", "tier": "Tier1",
               "input": 1000, "output": 200},
    "Researcher": {"mind": "deepseek-flash", "tier": "Tier1",
                   "input": 3000, "output": 1000},
    "Writer": {"mind": "claude-haiku-4-5", "tier": "Tier1",
               "input": 3000, "output": 1500},
}
A_SOULS = {"model": {"mind": "claude-haiku-4-5", "tier": "Tier1",
                     "input": 4000, "output": 800}}


def _env_path(name: str) -> Path:
    v = os.environ.get(name)
    if not v or not Path(v).exists():
        pytest.fail("%s must name an existing path" % name)
    return Path(v)


@pytest.fixture(scope="session")
def pricing():
    from pricing import PricingTable
    p = _env_path("NLC_CORE_REPO") / "pricing" / "defaults.toml"
    return PricingTable.model_validate(tomllib.loads(p.read_text()))


G0_B = Path(__file__).resolve().parent / "fixtures" / "B_chain.nous"
G0_B_SHA256 = ("231b7967c702a2f5c8ed117bf1a909476a608b05"
               "0703cf50a4b03e03b385a56b")


@pytest.fixture(scope="session")
def g0_b_text():
    raw = G0_B.read_bytes()
    if hashlib.sha256(raw).hexdigest() != G0_B_SHA256:
        pytest.fail("%s is not G0's B_chain.nous" % G0_B)
    return raw.decode("ascii")


class _St(TypedDict):
    x: int


def make_chain(names=("Router", "Researcher", "Writer")):
    from langgraph.graph import END, START, StateGraph
    g = StateGraph(_St)
    for n in names:
        g.add_node(n, lambda s: {"x": 1})
    g.add_edge(START, names[0])
    for a, b in zip(names, names[1:]):
        g.add_edge(a, b)
    g.add_edge(names[-1], END)
    return g.compile()


def make_tool(name):
    from langchain_core.tools import StructuredTool

    def f(q: str) -> str:
        return q
    return StructuredTool.from_function(f, name=name, description="t")


def make_agent(tool_names=("search_docs", "get_weather")):
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import (
        GenericFakeChatModel,
    )
    from langchain_core.messages import AIMessage

    class _Fake(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self

    model = _Fake(messages=iter([AIMessage(content="done")]))
    return create_agent(model, tools=[make_tool(n) for n in tool_names])


def decl_b(**over):
    d = dict(world="ResearchChain", cost_cap="0.20", currency="USD",
             max_ticks=1, souls={k: dict(v) for k, v in B_SOULS.items()})
    d.update(over)
    return d


def decl_a(**over):
    d = dict(world="AgentLoop", cost_cap="0.50", currency="USD",
             max_ticks=8, souls={k: dict(v) for k, v in A_SOULS.items()})
    d.update(over)
    return d


def core_checks(text, pricing):
    """C1 to C3 and the spec, with core's own code."""
    from parser import parse_nous
    from smt_emit import emit_smt
    from validator import validate_program
    from verifier import verify_program
    prog = parse_nous(text)
    v = validate_program(prog)
    vr = verify_program(prog, pricing, TODAY)
    spec = emit_smt(prog, pricing, source_text=text, today=TODAY)
    return prog, v, vr, spec


def trace(spec, rows):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
    )
    from nous_trace import TraceEnvelope, TraceEvent, sign_trace
    evs = [TraceEvent(seq=i, tick=r[0], soul=r[1], kind=r[2],
                      input_tokens=r[3], output_tokens=r[4],
                      tool_cost="0", action=r[5],
                      timestamp_utc="2026-10-23T00:00:00Z")
           for i, r in enumerate(rows)]
    env = TraceEnvelope(nous_version="g1", world_name=spec.world_name,
                        source_sha256=spec.source_sha256,
                        smt_spec_sha256=spec.sha256(),
                        pricing_sha256=spec.pricing_sha256, events=evs)
    return sign_trace(env, Ed25519PrivateKey.generate())
