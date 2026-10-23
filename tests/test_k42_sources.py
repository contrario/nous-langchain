"""K4.2's source check, added in G2 after the predictions were hashed:
no module imports langchain_core.load, prompt loading, or a langgraph
checkpoint module, so none can call loads, dumps, load_prompt or a
checkpoint deserializer."""
import ast
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent / "src" / "nous_langchain"
BANNED = ("langchain_core.load", "langchain_core.prompts.loading",
          "langchain.prompts.loading", "langgraph.checkpoint")


def _modules(path):
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            out.add(node.module)
            out |= {"%s.%s" % (node.module, a.name) for a in node.names}
    return out


def test_no_banned_module_is_imported():
    for f in sorted(PKG.glob("*.py")):
        hits = [m for m in _modules(f)
                if any(m == b or m.startswith(b + ".") for b in BANNED)]
        assert hits == [], f.name


def test_no_prompt_loader_is_named():
    for f in sorted(PKG.glob("*.py")):
        tree = ast.parse(f.read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {n.attr for n in ast.walk(tree)
                  if isinstance(n, ast.Attribute)}
        assert "load_prompt" not in names, f.name
