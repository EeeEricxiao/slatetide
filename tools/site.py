"""Assemble a zero-request HTML application from audited local assets."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import tempfile
from pathlib import Path

from experiments.evaluate import sha256
from experiments.fetch import ROOT
from tools.parameters import models

WEB = ROOT / "web"
STUDY = ROOT / "study"
LAB = ROOT / "docs/index.html"
MODULES = ("kernel", "predict", "ui", "flow", "lab", "study", "limits", "app")
IMPORT = re.compile(r'^import\s*\{([^}]+)\}\s*from\s*"\./(\w+)\.mjs";', re.MULTILINE)
EXPORT = re.compile(r"^export (?:async )?(?:class|function|const) (\w+)", re.MULTILINE)


def bundle():
    """Small closed set of named sibling imports, in topological order."""
    chunks = []
    known = {}
    for name in MODULES:
        code = (WEB / f"{name}.mjs").read_text("utf-8")
        if "</script" in code.lower():
            raise ValueError("closing tag in module")

        def resolve(match, known=known):
            names = {n.strip() for n in match[1].split(",") if n.strip()}
            if not names <= set(known[match[2]]):
                raise ValueError(f"unknown imports in {match[2]}")
            return f"const {{{match[1]}}} = mod_{match[2]};"

        code = IMPORT.sub(resolve, code)
        exports = EXPORT.findall(code)
        if len(exports) != code.count("export ") or "import " in code:
            raise ValueError(f"unsupported exports or imports in {name}")
        known[name] = exports
        body = re.sub("^export ", "", code, flags=re.MULTILINE)
        chunks.append(
            f"const mod_{name}=(()=>{{\n{body}\nreturn {{{','.join(exports)}}};\n}})();"
        )
    return "\n".join(chunks)


def rows(path: Path):
    def convert(x):
        try:
            return float(x)
        except ValueError:
            return x

    with path.open(encoding="utf-8") as f:
        return [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(f)]


def payload(wasm: Path):
    report = json.loads((STUDY / "wasm.json").read_bytes())
    if sha256(wasm) != report["wasm_sha256"]:
        raise ValueError("use the WebAssembly build validated by tools.match")
    estimates = STUDY / "estimates"
    return dict(
        wasm=base64.b64encode(wasm.read_bytes()).decode("ascii"),
        models=models(),
        summary=json.loads((estimates / "summary.json").read_bytes()),
        contrasts=rows(estimates / "contrasts.csv"),
        policies=rows(estimates / "policies.csv"),
        linkage=rows(estimates / "linkage.csv"),
        worlds=json.loads((STUDY / "simulation/worlds.json").read_bytes()),
        performance=rows(STUDY / "simulation/performance.csv"),
    )


def page(wasm: Path) -> bytes:
    data = json.dumps(payload(wasm), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = data.replace("<", "\\u003c")
    css = (WEB / "style.css").read_text("utf-8")
    body = (WEB / "index.html").read_text("utf-8")
    if body.count("//BUNDLE") != 1 or body.count("/*CSS*/") != 1:
        raise ValueError("missing template slots")
    code = bundle() + "\nconst payload=" + data + ";\nawait mod_app.mount(payload);"
    notices = "\n".join(
        (ROOT / filename).read_text("utf-8") for filename in ("LICENSE", "NOTICE.md")
    )
    if "--" in notices:
        raise ValueError("licenses must be safe inside an HTML comment")
    return (
        body.replace("/*CSS*/", css).replace("//BUNDLE", code) + "\n<!--\n" + notices + "-->\n"
    ).encode("utf-8")


def verify(path: Path):
    raw = path.read_bytes()
    value = raw.split(b"\nconst payload=", 1)[1]
    data, _ = json.JSONDecoder().raw_decode(value.decode("utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        wasm = Path(tmp) / "app.wasm"
        wasm.write_bytes(base64.b64decode(data["wasm"], validate=True))
        if page(wasm) != raw:
            raise ValueError("stale web assets or results")
    return len(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wasm", type=Path, help="Write the application from this verified binary")
    p.add_argument("--file", type=Path, default=LAB)
    args = p.parse_args()
    if args.wasm:
        args.file.parent.mkdir(exist_ok=True, parents=True)
        args.file.write_bytes(page(args.wasm))
    print(args.file.name, verify(args.file), "bytes verified")
