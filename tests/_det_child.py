"""K1.1 child: build the two graphs, serialize and emit, print digests."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from conftest import decl_a, decl_b, make_agent, make_chain  # noqa: E402
from nous_langchain.emit import emit_bytes  # noqa: E402
from nous_langchain.serialize import serialize  # noqa: E402

for label, graph, decl in (("agent", make_agent(), decl_a()),
                           ("chain", make_chain(), decl_b())):
    j = serialize(graph, **decl)
    n = emit_bytes(j).encode("ascii")
    print(label, hashlib.sha256(j).hexdigest(), hashlib.sha256(n).hexdigest())
