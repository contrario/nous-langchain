"""The workflows' shape: every action pinned to a commit, no token right
beyond reading outside release.yml's publish job, one definition of the
test job, and an installer pinned by hash."""
import re
from pathlib import Path

import pytest
import yaml

DOT = Path(__file__).resolve().parent.parent / ".github"
WF = {p.name: p.read_text() for p in sorted((DOT / "workflows").iterdir())}
DOC = {n: yaml.safe_load(t) for n, t in WF.items()}
LOCAL = "./.github/workflows/tests.yml"


def _on(name):
    return DOC[name][True]      # YAML 1.1 reads the key "on" as true


def _steps(name):
    return [s for j in DOC[name]["jobs"].values() for s in j.get("steps", [])]


def test_y01_the_three_workflows():
    assert set(WF) == {"release.yml", "tests.yml", "weekly.yml"}


@pytest.mark.parametrize("name", sorted(WF))
def test_y02_every_action_is_pinned_to_a_commit(name):
    uses = re.findall(r"uses: (.+)", WF[name])
    assert uses
    for u in uses:
        assert u == LOCAL or re.fullmatch(
            r"[\w.-]+/[\w./-]+@[0-9a-f]{40}  # v\d+\.\d+\.\d+", u), u


@pytest.mark.parametrize("name", sorted(WF))
def test_y03_rights(name):
    doc = DOC[name]
    assert doc["permissions"] == {}
    assert "pull_request_target" not in WF[name]
    assert "secrets." not in WF[name]
    for job, body in doc["jobs"].items():
        want = {"contents": "read"}
        if job == "all":
            want = {}
        if (name, job) == ("release.yml", "publish"):
            want = {"id-token": "write", "attestations": "write",
                    "contents": "read"}
        assert body["permissions"] == want, job


@pytest.mark.parametrize("name", sorted(WF))
def test_y04_no_checkout_keeps_its_token(name):
    outs = [s for s in _steps(name)
            if s.get("uses", "").startswith("actions/checkout@")]
    assert outs
    assert all(s["with"]["persist-credentials"] is False for s in outs)


@pytest.mark.parametrize("name", sorted(WF))
def test_y05_no_expression_inside_a_script(name):
    assert not [s["run"] for s in _steps(name) if "${{" in s.get("run", "")]


def test_y06_one_test_job():
    assert DOC["release.yml"]["jobs"]["test"]["uses"] == LOCAL
    assert DOC["release.yml"]["jobs"]["build"]["needs"] == "test"
    assert set(_on("tests.yml")) == {"push", "pull_request", "workflow_call"}
    assert _on("tests.yml")["push"] == {"branches": ["**"]}
    assert set(_on("release.yml")) == {"push"}


def test_y07_both_ends_of_the_range():
    m = DOC["tests.yml"]["jobs"]["test"]["strategy"]["matrix"]
    legs = {(p, r) for p in m["python"] for r in m["resolution"]}
    legs |= {(i["python"], i["resolution"]) for i in m["include"]}
    assert {("3.11", "lowest-direct"), ("3.11", "highest"),
            ("3.13", "highest")} <= legs
    assert "14.0.0" not in WF["tests.yml"] + WF["release.yml"]


def test_y08_the_installer_is_pinned_by_hash():
    lines = [ln for ln in (DOT / "uv.txt").read_text().splitlines()
             if ln and not ln.startswith("#")]
    assert len(lines) == 1
    assert re.fullmatch(r"uv==[\d.]+ --hash=sha256:[0-9a-f]{64}", lines[0])
    for name in ("tests.yml", "weekly.yml"):
        for s in _steps(name):
            if "uv pip" in s.get("run", "") and "Install" in s["name"]:
                assert "--require-hashes --no-deps -r .github/uv.txt" in (
                    s["run"])


def test_y09_the_suite_step_runs_when_the_range_is_too_narrow():
    steps = DOC["weekly.yml"]["jobs"]["latest"]["steps"]
    names = [s.get("name") for s in steps]
    i = names.index("The declared range admits the newest")
    j = names.index("The suite with the range lifted")
    assert i < j and steps[j]["if"] == "${{ !cancelled() }}"
    assert steps[j]["env"]["NLC_LIFT_RANGE"] == "1"


def test_y10_the_package_has_no_switch_for_the_range():
    src = DOT.parent / "src" / "nous_langchain"
    assert not [p.name for p in src.glob("*.py")
                if "NLC_LIFT_RANGE" in p.read_text()
                or "environ" in p.read_text()]
