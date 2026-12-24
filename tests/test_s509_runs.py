"""One recorder, one run: attached (70), not reused (71), a resume of the
run excepted; bound to the manifest nous verify wrote (72); over core's
own modules (73)."""
import asyncio
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool

from conftest import TODAY
from g2_support import (STAMP, Fake, agent, ai, conform, invoke, kinds,
                        recorder, spec_of, tool)
from nous_langchain import record
from nous_langchain.emit import emit_bytes
from nous_langchain.record import NousRecorder, RecorderRefused
from nous_langchain.serialize import serialize
from test_seal_flow import _nous, _prices, _seal

SRC = Path(__file__).resolve().parent.parent / "src"
MIND = "gpt-4o-mini"
INP = {"messages": [("user", "hi")]}


def _decl(graph, cap="5.00", ticks=8):
    return serialize(graph, world="W", cost_cap=cap, currency="USD",
                     max_ticks=ticks,
                     souls={"model": {"mind": MIND, "tier": "Tier1",
                                      "input": 1000, "output": 200}})


def _fake(*script):
    return Fake(model=MIND, script=list(script) or [ai()])


def _code(rec):
    with pytest.raises(RecorderRefused) as e:
        rec.finalize()
    return e.value.code


def _asking():
    return _fake(ai(tools=("search_docs",)), ai())


def test_u01_a_recorder_left_out_of_the_run_refuses_70(pricing):
    m = _asking()
    g = agent(m)
    rec = recorder(_decl(g), pricing)
    g.invoke(INP)
    assert m.calls == 2 and _code(rec) == 70


@pytest.mark.parametrize("how", ["invoke", "stream", "ainvoke", "astream",
                                 "events"])
def test_u02_one_run_is_one_run_however_it_is_called(pricing, how):
    m = _asking()
    g = agent(m)
    decl = _decl(g)
    rec = recorder(decl, pricing)
    cfg = {"callbacks": [rec]}

    async def drain(it):
        async for _ in it:
            pass
    if how == "invoke":
        g.invoke(INP, cfg)
    elif how == "stream":
        list(g.stream(INP, cfg))
    elif how == "ainvoke":
        asyncio.run(g.ainvoke(INP, cfg))
    elif how == "astream":
        asyncio.run(drain(g.astream(INP, cfg)))
    else:
        asyncio.run(drain(g.astream_events(INP, cfg, version="v2")))
    env = rec.finalize()
    assert len(kinds(env, "llm_call")) == m.calls == 2
    assert len(kinds(env, "tool_call")) == 1
    assert conform(decl, pricing, env).ok


@pytest.mark.parametrize("how", ["twice", "batch", "abatch"])
def test_u03_two_runs_refuse_71(pricing, how):
    g = agent(_fake())
    rec = recorder(_decl(g), pricing)
    cfg = {"callbacks": [rec]}
    if how == "twice":
        invoke(g, rec)
        invoke(g, rec)
    elif how == "batch":
        g.batch([INP, INP], cfg)
    else:
        asyncio.run(g.abatch([INP, INP], cfg))
    assert _code(rec) == 71


def _approval(**kw):
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver
    m = _asking()
    return m, create_agent(m, tools=[tool("search_docs")],
                           checkpointer=InMemorySaver(), **kw)


def _hitl():
    from langchain.agents.middleware import HumanInTheLoopMiddleware
    return _approval(middleware=[HumanInTheLoopMiddleware(
        interrupt_on={"search_docs": True})])


def _approve():
    from langgraph.types import Command
    return Command(resume={"decisions": [{"type": "approve"}]})


def _cfg(rec, thread="1"):
    return {"callbacks": [rec], "configurable": {"thread_id": thread}}


@pytest.mark.parametrize("how", ["approval", "breakpoint"])
def test_u04_a_resume_is_the_same_run(pricing, how):
    m, g = (_hitl() if how == "approval"
            else _approval(interrupt_before=["tools"]))
    decl = _decl(g)
    rec = recorder(decl, pricing)
    g.invoke(INP, _cfg(rec))
    assert m.calls == 1
    g.invoke(_approve() if how == "approval" else None, _cfg(rec))
    env = rec.finalize()
    assert len(kinds(env, "llm_call")) == m.calls == 2
    assert len(kinds(env, "tool_call")) == 1
    assert conform(decl, pricing, env).ok


def test_u05_a_new_turn_on_the_thread_is_another_run(pricing):
    m, g = _hitl()
    rec = recorder(_decl(g), pricing)
    g.invoke(INP, _cfg(rec))
    g.invoke(_approve(), _cfg(rec))
    g.invoke(INP, _cfg(rec))
    assert _code(rec) == 71


def test_u06_a_resume_of_another_thread_is_another_run(pricing):
    m, g = _hitl()
    other = recorder(_decl(g), pricing)
    g.invoke(INP, _cfg(other, "2"))
    rec = recorder(_decl(g), pricing)
    m2, g2 = _hitl()
    g2.invoke(INP, _cfg(rec, "1"))
    g.invoke(_approve(), _cfg(rec, "2"))
    assert _code(rec) == 71


@pytest.mark.parametrize("runs", [1, 2])
def test_u07_runs_inside_an_outer_chain_the_recorder_does_not_see(
        pricing, runs):
    g = agent(_fake())
    rec = recorder(_decl(g), pricing)

    def outer(x):
        for _ in range(runs):
            g.invoke(INP, {"callbacks": [rec]})
        return x
    RunnableLambda(outer).invoke("go")
    if runs == 2:
        assert _code(rec) == 71
    else:
        assert len(rec.finalize().events) == 1


def test_u08_a_chain_inside_a_tool_is_no_second_run(pricing):
    def search_docs(q: str) -> str:
        return RunnableLambda(lambda x: x).invoke(q)
    from langchain.agents import create_agent
    m = _asking()
    g = create_agent(m, tools=[StructuredTool.from_function(
        search_docs, description="t")])
    rec = recorder(_decl(g), pricing)
    invoke(g, rec)
    assert len(rec.finalize().events) == 3


def test_u09_a_chain_inside_a_retriever_is_no_second_run(pricing):
    class R(BaseRetriever):
        def _get_relevant_documents(self, query, *, run_manager):
            RunnableLambda(lambda x: x).invoke(
                query, {"callbacks": run_manager.get_child()})
            return []

    def search_docs(q: str) -> str:
        return str(R().invoke(q))
    from langchain.agents import create_agent
    g = create_agent(_asking(), tools=[StructuredTool.from_function(
        search_docs, description="t")])
    rec = recorder(_decl(g), pricing)
    invoke(g, rec)
    assert len(rec.finalize().events) == 3


def _verified(tmp_path, graph, cap="5.00", want=0):
    work = tmp_path / "w"
    work.mkdir(exist_ok=True)
    decl = _decl(graph, cap=cap)
    (work / "a.nous").write_text(emit_bytes(decl))
    p = _nous(["verify", "a.nous", "--smt", "--no-lint", "--prices",
               _prices(), "--key-path", str(tmp_path / "key"),
               "--manifest-out", "m.json"], work, tmp_path)
    assert (p.returncode == 0) == (want == 0), p.stdout + p.stderr
    return work, decl


def test_u10_from_the_manifest_to_cores_verdict(pricing, tmp_path):
    g = agent(_asking())
    work, decl = _verified(tmp_path, g)
    rec = NousRecorder.from_manifest(
        decl, pricing, (work / "m.json").read_text(), clock=lambda: STAMP)
    invoke(g, rec)
    (work / "run.json").write_text(
        json.dumps(rec.finalize().persisted_dict(), indent=2))
    assert _seal(["run.json", "s.json"], work, tmp_path).returncode == 0
    c = _nous(["conformance", "verify", "s.json", "--manifest", "m.json",
               "--prices", _prices(), "--source", "a.nous"], work, tmp_path,
              day=TODAY)
    assert c.returncode == 0, c.stdout + c.stderr


def test_u19_the_readmes_code_runs(tmp_path, monkeypatch):
    import re
    import textwrap
    readme = (SRC.parent / "README.md").read_text()
    blocks = re.findall(r"   ```python\n(.*?)   ```\n", readme, re.S)
    assert len(blocks) == 1
    g = agent(_asking())
    work, decl = _verified(tmp_path, g)
    (work / "X.json").write_bytes(decl)
    (work / "P.toml").write_bytes(Path(_prices()).read_bytes())
    monkeypatch.chdir(work)
    exec(textwrap.dedent(blocks[0]), {"graph": g, "inputs": INP})
    assert _seal(["run.json", "s.json"], work, tmp_path).returncode == 0
    c = _nous(["conformance", "verify", "s.json", "--manifest", "m.json",
               "--prices", "P.toml", "--source", "a.nous"], work, tmp_path)
    assert c.returncode == 0, c.stdout + c.stderr


def _refused(decl, pricing, text):
    with pytest.raises(RecorderRefused) as e:
        NousRecorder.from_manifest(decl, pricing, text)
    return e.value.code


def test_u11_a_manifest_of_another_declaration_refuses_63(pricing,
                                                          tmp_path):
    g = agent(_fake())
    work, _ = _verified(tmp_path, g)
    assert _refused(_decl(g, cap="4.00"), pricing,
                    (work / "m.json").read_text()) == 63


@pytest.mark.parametrize("field,value", [
    ("smt_spec_sha256", "0" * 64), ("verdict", "refuted"),
    ("nous_version", "0.0.0")])
def test_u12_an_edited_manifest_refuses_72(pricing, tmp_path, field, value):
    g = agent(_fake())
    work, decl = _verified(tmp_path, g)
    doc = json.loads((work / "m.json").read_text())
    assert doc[field] != value
    doc[field] = value
    assert _refused(decl, pricing, json.dumps(doc)) == 72


@pytest.mark.parametrize("text", ["", "{", "{}", "[]", '{"signature": 1}'])
def test_u13_not_a_manifest_refuses_72(pricing, text):
    assert _refused(_decl(agent(_fake())), pricing, text) == 72


def test_u14_a_signed_manifest_that_is_not_proven_refuses_72(pricing,
                                                             tmp_path):
    g = agent(_fake())
    work, decl = _verified(tmp_path, g, cap="0.0001", want=1)
    text = (work / "m.json").read_text()
    assert json.loads(text)["verdict"] != "proven"
    assert _refused(decl, pricing, text) == 72


SHADOW = """
import sys
sys.path.insert(0, %r)
sys.path.insert(0, "")
import nous_langchain.record as r
assert "manifest" not in sys.modules
try:
    if %r == "manifest":
        r.NousRecorder.from_manifest(b"{}", None, "{}")
    r.NousRecorder(b"{}", None, nous_version="t", source_sha256="",
                   smt_spec_sha256="", pricing_sha256="")
except r.RecorderRefused as e:
    print(e.code, e.reason)
"""


@pytest.mark.parametrize("shadow", ["pricing", "manifest", ""])
def test_u15_an_applications_own_module_refuses_73(tmp_path, shadow):
    if shadow:
        (tmp_path / (shadow + ".py")).write_text(
            "class PricingTable:\n    pass\nprint('RAN')\n")
    p = subprocess.run([sys.executable, "-c", SHADOW % (str(SRC), shadow)],
                       cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-1500:]
    # record imports pricing itself; manifest is refused before it runs
    ran, out = p.stdout.count("RAN\n"), p.stdout.replace("RAN\n", "")
    assert ran == (1 if shadow == "pricing" else 0)
    code, reason = out.split(" ", 1)
    assert code == ("73" if shadow else "61"), p.stdout
    assert not shadow or str(tmp_path / (shadow + ".py")) in reason


@pytest.mark.parametrize("dist", ["none", "editable"])
def test_u16_an_install_that_lists_no_module_is_not_checked(monkeypatch,
                                                            dist):
    class D:
        files = []

    def find(name):
        if dist == "none":
            raise importlib.metadata.PackageNotFoundError(name)
        return D()
    monkeypatch.setattr(record.importlib.metadata, "distribution", find)
    monkeypatch.setattr(record.sys.modules["pricing"], "__file__", "/x.py")
    record._check_core()


def test_u17_the_order_an_open_call_is_named_before_70(pricing):
    import uuid
    rec = recorder(_decl(agent(_fake())), pricing)
    rec.on_chat_model_start({}, [[]], run_id=uuid.uuid4(),
                            metadata={"langgraph_node": "model",
                                      "ls_model_name": MIND})
    assert _code(rec) == 68


def test_u18_the_run_state_holds_ids_only(pricing):
    g = agent(_asking())
    rec = recorder(_decl(g), pricing)
    invoke(g, rec, text="SECRET-PROMPT")
    assert "SECRET-PROMPT" not in repr(vars(rec))
    assert {type(x).__name__ for x in rec._runs} == {"UUID"}
    assert spec_of(_decl(g), pricing)
