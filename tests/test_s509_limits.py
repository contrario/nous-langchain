"""README's "Known limits", each measured here on the nous-lang and
LangChain versions installed, so that the text and they cannot part."""
import contextvars
import importlib.metadata
import json
import re
import textwrap
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import MessagesState

from conftest import TODAY
from g2_support import (Fake, agent, ai, chain, conform, invoke, kinds,
                        recorder, tool)
from nous_langchain.emit import emit_bytes
from nous_langchain.record import NousRecorder, RecorderRefused
from nous_langchain.serialize import serialize
from test_seal_flow import _nous, _prices, _seal

README = (Path(__file__).resolve().parent.parent / "README.md").read_text()
CORE = tuple(int(x) for x in
             importlib.metadata.version("nous-lang").split(".")[:2])
MIND = "claude-haiku-4-5"
DATED = "claude-haiku-4-5-20251001"


def _decl(graph, mind=MIND, output=200):
    return serialize(graph, world="W", cost_cap="5.00", currency="USD",
                     max_ticks=8, souls={"model": {
                         "mind": mind, "tier": "Tier1", "input": 1000,
                         "output": output}})


def _refused(rec):
    with pytest.raises(RecorderRefused) as e:
        rec.finalize()
    return e.value.code


@pytest.mark.parametrize("name", ["gpt-5.2", "gemini-3.1-pro-preview",
                                  "gemini-2.5-flash", DATED])
def test_l01_names_core_does_not_price(pricing, name):
    assert name in README
    g = agent(Fake(model=name, script=[ai()]))
    rec = recorder(_decl(g), pricing)
    invoke(g, rec)
    assert _refused(rec) == 65


def test_l02_the_names_core_spells_otherwise(pricing):
    for name in ("gpt-5-2", "gemini-3-1-pro"):
        assert name in README and pricing.resolve(name)[0] == name


def test_l03_readmes_alias_prices_a_dated_id(tmp_path):
    from pricing import load_pricing
    blocks = re.findall(r"  ```toml\n(.*?)  ```\n", README, re.S)
    assert len(blocks) == 1
    alias = textwrap.dedent(blocks[0])
    assert list(tomllib.loads(alias)["models"]) == [DATED]
    (tmp_path / "P.toml").write_text(
        Path(_prices()).read_text() + "\n" + alias)
    g = agent(Fake(model=DATED, script=[ai()]))
    decl = _decl(g)
    (tmp_path / "X.nous").write_text(emit_bytes(decl))
    p = _nous(["verify", "X.nous", "--smt", "--no-lint", "--prices",
               "P.toml", "--key-path", str(tmp_path / "key"),
               "--manifest-out", "m.json"], tmp_path, tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    rec = NousRecorder.from_manifest(
        decl, load_pricing(tmp_path / "P.toml"),
        (tmp_path / "m.json").read_text())
    invoke(g, rec)
    env = rec.finalize()
    assert [e.soul for e in env.events] == ["model"]
    (tmp_path / "run.json").write_text(json.dumps(env.persisted_dict()))
    assert _seal(["run.json", "s.json"], tmp_path, tmp_path).returncode == 0

    def check(prices):
        return _nous(["conformance", "verify", "s.json", "--manifest",
                      "m.json", "--prices", prices, "--source", "X.nous"],
                     tmp_path, tmp_path).returncode
    assert check("P.toml") == 0
    assert check(_prices()) != 0


def test_l04_cores_top_level_modules():
    dist = importlib.metadata.distribution("nous-lang")
    names = set(dist.read_text("top_level.txt").split())
    assert len(names) > 100
    assert {"pricing", "parser", "trace_recorder"} <= names


def test_l05_a_providers_tool_and_an_embedding_are_not_seen(pricing):
    from langchain.agents import create_agent
    from langchain_core.embeddings import DeterministicFakeEmbedding

    def search_docs(q):
        return str(DeterministicFakeEmbedding(size=2).embed_query(q))
    m = Fake(model=MIND, script=[ai(tools=("search_docs",)), ai()])
    g = create_agent(m, tools=[tool("search_docs", search_docs),
                               {"type": "web_search_20250305",
                                "name": "web_search"}])
    decl = _decl(g)
    assert json.loads(decl)["events"] == ["search_docs"]
    rec = recorder(decl, pricing)
    invoke(g, rec)
    env = rec.finalize()
    assert [e.kind for e in env.events] == ["llm_call", "tool_call",
                                            "llm_call"]
    assert str(kinds(env, "tool_call")[0].tool_cost) == "0"


@pytest.mark.parametrize("stream_usage", [None, True])
def test_l06_streaming_through_another_base_url(pricing, stream_usage):
    import httpx
    from langchain_openai import ChatOpenAI
    asked = []

    def answer(request):
        body = json.loads(request.content)
        asked.append(body.get("stream_options"))
        head = {"id": "1", "object": "chat.completion.chunk", "created": 1,
                "model": "gpt-4o-mini"}
        parts = [{"choices": [{"index": 0, "finish_reason": "stop",
                               "delta": {"role": "assistant",
                                         "content": "ok"}}]}]
        if (body.get("stream_options") or {}).get("include_usage"):
            parts.append({"choices": [], "usage": {
                "prompt_tokens": 10, "completion_tokens": 2,
                "total_tokens": 12}})
        text = "".join("data: %s\n\n" % json.dumps({**head, **p})
                       for p in parts) + "data: [DONE]\n\n"
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=text)
    kw = {} if stream_usage is None else {"stream_usage": stream_usage}
    model = ChatOpenAI(
        model="gpt-4o-mini", api_key="x", base_url="http://gateway.test/v1",
        streaming=True, http_client=httpx.Client(
            transport=httpx.MockTransport(answer)), **kw)
    g = agent(model)
    rec = recorder(_decl(g, mind="gpt-4o-mini"), pricing)
    invoke(g, rec)
    if stream_usage:
        assert asked == [{"include_usage": True}]
        assert len(rec.finalize().events) == 1
    else:
        assert asked == [None] and _refused(rec) == 66


def test_l07_an_answer_from_langchains_cache(pricing):
    from langchain_core.caches import InMemoryCache
    from langchain_core.globals import set_llm_cache
    m = Fake(model=MIND, script=[ai(usage=(123, 45))])
    g = chain({"model": m}, {"model": 2})
    rec = recorder(_decl(g), pricing)
    set_llm_cache(InMemoryCache())
    try:
        g.invoke({"n": 0}, {"callbacks": [rec]})
    finally:
        set_llm_cache(None)
    assert m.calls == 1
    assert [(e.tick, e.input_tokens, e.output_tokens)
            for e in rec.finalize().events] == [(0, 123, 45), (1, 123, 45)]


def test_l08_reasoning_tokens_by_core_version():
    from pricing import PricingTable
    doc = tomllib.loads(Path(_prices()).read_text())
    doc["models"]["deepseek-r1"]["verified_date"] = TODAY
    prices = PricingTable.model_validate(doc)
    g = agent(Fake(model="deepseek-r1", script=[ai(usage=(1000, 3000))]))
    decl = _decl(g, mind="deepseek-r1", output=3000)
    rec = recorder(decl, prices)
    invoke(g, rec)
    got = conform(decl, prices, rec.finalize()).realized_total
    assert "before 13.0.0" in README
    assert got == ("0.03355" if CORE < (13, 0) else "0.00715")
    assert got in README


def test_l09_the_providers_clients_retry_twice():
    from langchain_anthropic import ChatAnthropic
    from langchain_openai import ChatOpenAI
    assert "retry twice by default" in README
    a = ChatAnthropic(model=MIND, api_key="x")
    o = ChatOpenAI(model="gpt-4o-mini", api_key="x")
    assert a._client.max_retries == o.root_client.max_retries == 2


def test_l10_a_worker_that_keeps_the_first_runs_context(pricing):
    """What a pool shared by two runs does on CPython 3.14 with
    thread_inherit_context, done by hand on any version."""
    assert "thread_inherit_context" in README
    m, kept = Fake(model="gpt-4o-mini", script=[ai()]), []

    def node(s):
        if not kept:
            kept.append(contextvars.copy_context())
        with ThreadPoolExecutor(1) as ex:
            return {"messages": [ex.submit(kept[0].run, m.invoke,
                                           s["messages"]).result()]}
    b = StateGraph(MessagesState)
    b.add_node("model", node)
    b.add_edge(START, "model")
    b.add_edge("model", END)
    g = b.compile()
    decl = _decl(g, mind="gpt-4o-mini")
    first, second = (recorder(decl, pricing) for _ in range(2))
    invoke(g, first)
    invoke(g, second)
    assert _refused(second) == 74
    assert len(kinds(first.finalize(), "llm_call")) == m.calls == 2
