"""K4.4: the wording lint over the package's own text and tools/. It
refuses a translation framing ("translat", "import your", "convert
your"), any enforcement word, the reserved claim words, and "complete",
which no trace is called. Tests are not scanned: they hold the planted
phrases that drive this check red."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = [
    r"translat", r"import your", r"convert your", r"\benforc",
    r"\bprov(e|es|en|ed|ing)\b", r"\bproofs?\b", r"\bguarantee[sd]?\b",
    r"\bensure[sd]?\b", r"\bprevent(s|ed)?\b",
    r"\bcomplete(ly|ness)?\b",
]
_RX = [re.compile(p, re.IGNORECASE) for p in PATTERNS]


# The one line that must hold a reserved word: core's own value in a
# manifest, compared and never claimed.
CORE_VALUE = ("record.py", 'VERDICT = "proven"')


def scanned():
    files = [ROOT / n for n in ("README.md", "LICENSE", "pyproject.toml",
                                "CHANGELOG.md", "SECURITY.md")]
    files += sorted((ROOT / "src").rglob("*.py"))
    files += sorted((ROOT / "tools").rglob("*.py"))
    return files


def test_tools_are_scanned():
    assert ROOT / "tools" / "nlc_seal.py" in scanned()


def violations(path):
    out = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if (path.name, line) == CORE_VALUE:
            continue
        for rx in _RX:
            if rx.search(line):
                out.append("%s:%d %s" % (path.name, n, rx.pattern))
    return out


def test_every_scanned_file_exists():
    for f in scanned():
        assert f.is_file(), f


def test_the_exempt_line_is_there_once():
    lines = (ROOT / "src" / "nous_langchain" / "record.py").read_text()
    assert lines.splitlines().count(CORE_VALUE[1]) == 1


def test_package_text_is_clean():
    hits = [v for f in scanned() for v in violations(f)]
    assert hits == []


@pytest.mark.parametrize("phrase", [
    "it translates your agent", "Import your graph here",
    "convert your code", "LangChain enforces the bound",
    "this proves the cost", "a proof of the run",
    "guaranteed safe", "ensures the cap", "prevents overspend",
    "a complete trace"])
def test_each_pattern_fires(tmp_path, phrase):
    f = tmp_path / "x.md"
    f.write_text("clean line\n%s\n" % phrase)
    assert violations(f), phrase


def test_the_header_is_clean():
    from nous_langchain.emit import HEADER
    assert not any(rx.search(HEADER) for rx in _RX)
