"""S509 gate REL: the first PyPI release, 0.1.0. The metadata (AUDIT F19),
the langgraph-prebuilt range (F20), the sdist's test tree, and the
release workflow's shape: pinned actions, publish rights in one job."""
import re
import tomllib
from pathlib import Path

import pytest

from conftest import decl_b, make_chain
from nous_langchain import serialize as S

ROOT = Path(__file__).resolve().parent.parent
PY = tomllib.loads((ROOT / "pyproject.toml").read_text())
WF = ROOT / ".github" / "workflows" / "release.yml"


def test_r01_license_is_an_spdx_string():
    assert PY["project"]["license"] == "MIT"
    assert PY["project"]["license-files"] == ["LICENSE"]
    assert any(re.fullmatch(r"setuptools>=(7[7-9]|[89]\d)(\.\d+)*", r)
               for r in PY["build-system"]["requires"])


def test_r02_readme_and_version():
    assert PY["project"]["readme"] == "README.md"
    v = PY["project"]["version"]
    assert v == "0.1.1"
    status = [ln for ln in (ROOT / "README.md").read_text().splitlines()
              if ln.startswith("Status:")]
    assert status and status[0].startswith("Status: %s," % v)


def test_r03_prebuilt_is_pinned():
    assert "langgraph-prebuilt>=1.1.0,<1.3" in PY["project"]["dependencies"]


@pytest.mark.range_limit
@pytest.mark.parametrize("ver", ["1.3.0", "1.0.9", "2.0.0", "1.1.0rc1"])
def test_r04_prebuilt_outside_range_refuses_31(tmp_path, monkeypatch, ver):
    monkeypatch.setattr(S, "_prebuilt_version", lambda: ver)
    with pytest.raises(S.SerializeRefused) as e:
        S.write(make_chain(), tmp_path / "d.json", tmp_path / "d.nous",
                **decl_b())
    assert e.value.code == 31 and "langgraph-prebuilt" in e.value.reason
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("ver", ["1.1.0", "1.2.0"])
def test_r05_prebuilt_inside_range_writes(tmp_path, monkeypatch, ver):
    monkeypatch.setattr(S, "_prebuilt_version", lambda: ver)
    S.write(make_chain(), tmp_path / "d.json", tmp_path / "d.nous",
            **decl_b())
    assert (tmp_path / "d.json").exists() and (tmp_path / "d.nous").exists()


def test_r06_workflow_pins_actions_and_confines_publish_rights():
    text = WF.read_text()
    lines = text.splitlines()
    uses = [ln.strip() for ln in lines if ln.strip().startswith(("uses:",
                                                                 "- uses:"))]
    local = "uses: ./.github/workflows/tests.yml"
    assert uses.count(local) == 1
    assert all(re.search(r"uses: [\w./-]+@[0-9a-f]{40}\s+#", u)
               for u in uses if u != local), uses
    assert "\npermissions: {}\n" in text
    assert "pull_request" not in text and 'tags: ["v*.*.*"]' in text
    jobs = re.split(r"\n  (?=[a-z]+:\n)", text.split("\njobs:\n", 1)[1])
    by = {j.split(":", 1)[0].strip(): j for j in jobs}
    assert set(by) == {"test", "build", "publish"}, sorted(by)
    for name, body in by.items():
        assert ("id-token: write" in body) == (name == "publish"), name
    assert "name: pypi" in by["publish"]
    assert "pypa/gh-action-pypi-publish@" in by["publish"]


def test_r07_sdist_carries_the_test_tree():
    m = (ROOT / "MANIFEST.in").read_text().split()
    text = " ".join(m)
    assert all("graft %s" % d in text for d in ("tests", "tools", ".github"))
