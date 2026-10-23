"""K1.8: the emitted file says it is a declaration never run by NOUS, and
no module of nous_langchain imports any module of core."""
import ast
import importlib.metadata
import sys
from pathlib import Path

from conftest import decl_b, make_chain
from nous_langchain.emit import HEADER, emit_bytes
from nous_langchain.serialize import serialize

PKG = Path(__file__).resolve().parent.parent / "src" / "nous_langchain"


def test_header_leads_every_emitted_file():
    text = emit_bytes(serialize(make_chain(), **decl_b()))
    assert text.startswith(HEADER)
    assert "never run by NOUS" in HEADER
    assert all(line.startswith("#") for line in HEADER.splitlines())


def _imports(path):
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            out.add(node.module.split(".")[0])
    return out


def _core_top_level():
    dist = importlib.metadata.distribution("nous-lang")
    names = set(dist.read_text("top_level.txt").split())
    assert len(names) > 50
    return names


def test_no_module_imports_core():
    core = _core_top_level()
    for f in sorted(PKG.glob("*.py")):
        assert not (_imports(f) & core), f.name


def test_emit_imports_only_the_standard_library():
    assert _imports(PKG / "emit.py") <= set(sys.stdlib_module_names)


def test_serialize_imports_only_stdlib_langgraph_and_its_package():
    allowed = set(sys.stdlib_module_names) | {"langgraph", "nous_langchain"}
    assert _imports(PKG / "serialize.py") <= allowed
