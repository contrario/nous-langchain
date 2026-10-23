"""K1.4, re-scoped by the 00:27Z ruling: the emitter loads no LangChain;
the serializer, the control, does. Run in fresh interpreters with the
real langgraph installed, so an import would succeed and show."""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
PROBE = """
import sys
sys.path.insert(0, %r)
import importlib
importlib.import_module(%r)
P = ("langchain", "langgraph", "langchain_core")
hit = sorted(k for k in sys.modules
             if any(k == p or k.startswith(p + ".") for p in P))
print(",".join(hit))
"""


def _loaded(module):
    code = PROBE % (str(SRC), module)
    p = subprocess.run([sys.executable, "-I", "-c", code],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    return [x for x in p.stdout.strip().split(",") if x]


def test_langgraph_is_installed_so_the_check_can_see_it():
    import importlib.util
    assert importlib.util.find_spec("langgraph") is not None


def test_emit_loads_no_langchain():
    assert _loaded("nous_langchain.emit") == []


def test_serialize_loads_langgraph_control():
    assert "langgraph" in _loaded("nous_langchain.serialize")
