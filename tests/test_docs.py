"""Run the public Python snippets and resolve links from a clean sdist."""

import importlib.util
import re
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

import pytest

import slatetide

ROOT = Path(__file__).resolve().parents[1]
CODE = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
LINK = re.compile(r"\]\(([^()\s]+)\)")


@pytest.mark.parametrize(
    "name", ["README.md", "README.zh-CN.md", "examples/README.md", "study/allocation.md"]
)
def test_public_python_recipes(name):
    path = ROOT / name
    examples = CODE.findall(path.read_text("utf-8"))
    assert examples
    namespace = {"__name__": "__main__"}
    for code in examples:
        if "import torch" in code and importlib.util.find_spec("torch") is None:
            continue
        exec(compile(code, name, "exec"), namespace)


def headings(path):
    for text in path.read_text("utf-8").splitlines():
        if text.startswith("#"):
            yield re.sub(r"[^\w\- ]", "", text.lstrip("# ").lower()).replace(" ", "-")


def test_local_links():
    locations = [
        ROOT,
        ROOT / "native",
        ROOT / "examples",
        ROOT / "study",
        ROOT / "study/benchmark",
    ]
    for directory in locations:
        for path in directory.glob("*.md"):
            for target in LINK.findall(path.read_text("utf-8")):
                parsed = urlsplit(target)
                if parsed.scheme:
                    continue
                dest = (path.parent / parsed.path).resolve() if parsed.path else path
                assert dest.is_relative_to(ROOT) and dest.exists(), (path, target)
                if parsed.fragment and dest.suffix == ".md":
                    assert parsed.fragment in set(headings(dest)), (path, target)


def test_project_versions_match_the_installed_library():
    version = slatetide.__version__
    assert (
        tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
        == version
    )
    assert f"VERSION {version} LANGUAGES C" in (ROOT / "native/CMakeLists.txt").read_text(
        "utf-8"
    )
    assert f"v{version}</div>" in (ROOT / "web/app.mjs").read_text("utf-8")
