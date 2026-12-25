"""K1.8: the emitted file says it is a declaration never run by NOUS, and
neither emit.py nor serialize.py imports any module of core. G2 narrows
the second half: record.py imports trace_recorder and pricing of core,
its manifest inside from_manifest alone, and nothing else of it."""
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


def test_emit_and_serialize_import_no_core_module():
    core = _core_top_level()
    for name in ("__init__.py", "emit.py", "serialize.py"):
        assert not (_imports(PKG / name) & core), name


def test_every_module_is_checked():
    assert sorted(f.name for f in PKG.iterdir()
                  if f.name != "__pycache__") == [
        "__init__.py", "emit.py", "py.typed", "record.py", "serialize.py"]


def test_record_imports_three_core_modules_and_langchain_core():
    core = _core_top_level()
    got = _imports(PKG / "record.py")
    assert got & core == {"trace_recorder", "pricing", "manifest"}
    allowed = (set(sys.stdlib_module_names) | {"langchain_core",
               "nous_langchain", "trace_recorder", "pricing", "manifest"})
    assert got <= allowed


def test_record_loads_cores_manifest_only_in_from_manifest():
    text = (PKG / "record.py").read_text()
    lines = [ln for ln in text.splitlines() if "from manifest " in ln]
    assert len(lines) == 1 and lines[0].startswith("        from manifest ")
    assert "import manifest" not in text


def test_emit_imports_only_the_standard_library():
    assert _imports(PKG / "emit.py") <= set(sys.stdlib_module_names)


def test_serialize_imports_only_stdlib_langgraph_and_its_package():
    allowed = set(sys.stdlib_module_names) | {"langgraph", "nous_langchain"}
    assert _imports(PKG / "serialize.py") <= allowed
