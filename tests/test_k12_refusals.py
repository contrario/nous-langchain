"""K1.2: serializer refusals, each writing no file."""
from typing import TypedDict

import pytest

from conftest import decl_a, decl_b, make_agent, make_chain
from nous_langchain import serialize as S


def _refuses_and_writes_nothing(tmp_path, graph, **decl):
    j, n = tmp_path / "d.json", tmp_path / "d.nous"
    with pytest.raises(S.SerializeRefused):
        S.write(graph, j, n, **decl)
    assert not j.exists() and not n.exists()
    assert list(tmp_path.iterdir()) == []


def test_node_name_outside_identifiers(tmp_path):
    g = make_chain(("Router", "my-node", "Writer"))
    souls = decl_b()["souls"]
    souls["my-node"] = souls.pop("Researcher")
    _refuses_and_writes_nothing(tmp_path, g, **decl_b(souls=souls))


def test_tool_name_outside_identifiers(tmp_path):
    _refuses_and_writes_nothing(
        tmp_path, make_agent(("search_docs", "tavily-search")), **decl_a())


def test_subgraph_node(tmp_path):
    from langgraph.graph import END, START, StateGraph

    class St(TypedDict):
        x: int
    sub = StateGraph(St)
    sub.add_node("s", lambda s: {"x": 2})
    sub.add_edge(START, "s")
    sub.add_edge("s", END)
    g = StateGraph(St)
    g.add_node("Router", lambda s: {"x": 1})
    g.add_node("Inner", sub.compile())
    g.add_edge(START, "Router")
    g.add_edge("Router", "Inner")
    g.add_edge("Inner", END)
    souls = {"Router": decl_b()["souls"]["Router"]}
    _refuses_and_writes_nothing(tmp_path, g.compile(), **decl_b(souls=souls))


def test_object_without_builder(tmp_path):
    _refuses_and_writes_nothing(tmp_path, object(), **decl_b())


def test_toolnode_without_tools_by_name(tmp_path):
    from langgraph.prebuilt import ToolNode
    g = make_agent()
    tn = g.builder.nodes["tools"].runnable
    assert isinstance(tn, ToolNode)
    del tn._tools_by_name
    with pytest.raises(AttributeError):
        tn.tools_by_name
    _refuses_and_writes_nothing(tmp_path, g, **decl_a())


@pytest.mark.range_limit
@pytest.mark.parametrize("ver", ["1.4.0", "1.2.15", "2.0.0", "1.2.16rc1"])
def test_langgraph_outside_pinned_range(tmp_path, monkeypatch, ver):
    monkeypatch.setattr(S, "_langgraph_version", lambda: ver)
    _refuses_and_writes_nothing(tmp_path, make_chain(), **decl_b())


@pytest.mark.parametrize("ver", ["1.2.16", "1.3.0", "1.3.6"])
def test_langgraph_inside_pinned_range(tmp_path, monkeypatch, ver):
    monkeypatch.setattr(S, "_langgraph_version", lambda: ver)
    j, n = tmp_path / "d.json", tmp_path / "d.nous"
    S.write(make_chain(), j, n, **decl_b())
    assert j.exists() and n.exists()


def test_declared_node_not_in_graph(tmp_path):
    souls = decl_b()["souls"]
    souls["Ghost"] = dict(souls["Router"])
    _refuses_and_writes_nothing(tmp_path, make_chain(), **decl_b(souls=souls))


def test_not_a_compiled_graph(tmp_path):
    from langgraph.graph import StateGraph

    class St(TypedDict):
        x: int
    _refuses_and_writes_nothing(tmp_path, StateGraph(St), **decl_b())
