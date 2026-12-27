"""Exercise the public single-file lab headlessly with no external requests."""

from __future__ import annotations

import argparse
import contextlib
import csv
import functools
import http.server
import json
import subprocess
import sys
import threading
import urllib.parse
from pathlib import Path

import numpy as np
from playwright.sync_api import Page, sync_playwright

from slatetide import solve


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@contextlib.contextmanager
def address(path, serve=False):
    if serve:
        handler = functools.partial(QuietHandler, directory=path.parent)
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}/{urllib.parse.quote(path.name)}"
            finally:
                server.shutdown()
                t.join()
    else:
        yield path.as_uri()


def choose(page, group, value):
    page.locator(f'#{group} [data-value="{value}"]').click()


def visit(page, name):
    page.locator(f'nav a[href="#{name}"]').click()
    page.locator(f'main[data-page="{name}"]').wait_for()


def size(page, width, height=960):
    page.set_viewport_size(dict(width=width, height=height))


def crop(page, out, name):
    page.screenshot(
        path=out / f"{name}.png",
        full_page=True,
        animations="disabled",
    )


def cover(page: Page, out: Path, language: str):
    """Capture the complete controls and diagram at the initial draw."""
    frame = page.locator(".workspace").bounding_box()
    y = round(frame["y"] + frame["height"])
    page.screenshot(
        path=out / f"lab-{language}-cover.png",
        clip=dict(x=0, y=0, width=page.viewport_size["width"], height=y + 22),
        animations="disabled",
    )


def gallery(page: Page, out: Path):
    size(page, 1360)
    cover(page, out, "en")
    size(page, 1440)
    crop(page, out, "lab")
    choose(page, "catalog", "all")
    crop(page, out, "all")
    choose(page, "view-mode", "matrix")
    crop(page, out, "matrix")
    visit(page, "study")
    crop(page, out, "study")
    visit(page, "limits")
    crop(page, out, "limits")
    page.locator("#language").click()
    visit(page, "lab")
    choose(page, "catalog", "toy")
    choose(page, "view-mode", "flow")
    size(page, 1360)
    cover(page, out, "zh")
    size(page, 1280)
    crop(page, out, "lab-zh")
    size(page, 390, 844)
    crop(page, out, "lab-zh-phone")
    visit(page, "study")
    crop(page, out, "study-zh-phone")
    visit(page, "limits")
    crop(page, out, "limits-zh-phone")
    page.locator("#language").click()
    size(page, 320, 680)
    visit(page, "lab")
    crop(page, out, "small")
    choose(page, "catalog", "all")
    crop(page, out, "small-all")
    page.locator("#language").click()


def received(page, button, stem):
    with page.expect_download() as event:
        page.locator("#" + button).click()
    download = event.value
    assert download.suggested_filename == f"slatetide-{stem}.csv"
    if button == "export-policy":
        report = subprocess.check_output(
            [sys.executable, "-m", "slatetide", "solve", str(download.path()), "--check"]
        )
        assert json.loads(report)["max_probability_error"] < 1e-9
    with download.path().open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def replay(page, source, n, scorer):
    """Reconstruct a policy from the exported CSV with the native Python build."""
    rows = received(page, "export-policy", source)
    assert len(rows) == n
    assert all(r["scorer"] == scorer for r in rows)
    assert all(r["catalog"] == source for r in rows)
    rows.sort(key=lambda r: int(r["item"]))
    assert [int(row["item"]) for row in rows] == list(range(n))
    scores = [[float(r[f"score{j}"]) for r in rows] for j in (1, 2, 3)]
    m = [[float(r[f"prob{j}"]) for r in rows] for j in (1, 2, 3)]
    p = solve(scores, float(rows[0]["budget"]), floor=float(rows[0]["floor"]))
    np.testing.assert_allclose(m, p.marginals, atol=2e-12, rtol=2e-11)
    np.testing.assert_allclose([float(r["appearance"]) for r in rows], p.marginals.sum(0))
    assert all(float(r["appearance"]) <= 1 + 1e-12 for r in rows)
    assert abs(float(page.inner_text("#expected")) - p.objective / 3) <= 0.050001
    slate = page.locator(".chosen").evaluate_all(
        "(els) => els.map(el => Number(el.dataset.item))"
    )
    assert len(set(slate)) == 3
    likelihood = p.ratio(slate) / p.slates
    value = page.inner_text("#joint").rstrip("%")
    decimals = len(value.split(".")[1])
    assert abs(float(value) - 100 * likelihood) <= 0.5001 * 10 ** (-decimals)
    return p, rows


def slider(page, id_, value):
    page.locator("#" + id_).fill(str(value))


def lab_checks(page):
    assert page.inner_text("#expected") == "78.4"
    assert page.inner_text("#ess") == "25.0%"
    assert page.inner_text("#peak") == "7.93×"
    assert page.inner_text("#active").split("/") == ["43 ", " 120"]
    assert page.locator(".band").count() == 18
    base, _ = replay(page, "toy", 6, "editable")
    assert base.icdf([0.18, 0.28, 0.93]).tolist() == [0, 2, 5]
    assert page.locator(".chosen").evaluate_all(
        "(els) => els.map(el => Number(el.dataset.item))"
    ) == [0, 2, 5]
    row = page.locator('[data-row="3"]')
    row.press("Enter")
    assert page.locator(".band.hot").count() == 3
    assert "Echo" in page.inner_text("#inspector")
    row.press("Escape")
    assert page.locator(".band.dim").count() == 0
    page.locator('[data-budget="0"]').click()
    assert page.inner_text("#ess") == "100.0%"
    assert page.inner_text("#expected") == "67.6"
    assert page.inner_text("#peak") == "1.00×"
    slider(page, "budget", 1000)
    assert page.inner_text("#budget-number") == "31"
    slider(page, "floor", 100)
    assert page.inner_text("#ess") == "100.0%"
    assert page.inner_text("#active").startswith("0 ")
    slider(page, "floor", 0)
    page.locator("#reset").click()
    assert page.inner_text("#floor-number") == "5%"
    assert page.inner_text("#budget-number") == "3"
    choose(page, "view-mode", "matrix")
    assert page.locator(".heat tbody tr").count() == 6
    assert not page.locator("#draw").is_visible()
    choose(page, "view-mode", "flow")
    # Dialog validation, cancellation, a completely flat score, then reset.
    page.locator("#edit-scores").click()
    first = page.locator('.editor input[name="s0"]')
    first.fill("-1")
    submit = page.locator('.editor button[type="submit"]')
    submit.click()
    assert first.evaluate("(el) => !el.validity.valid")
    page.locator("#restore").click()
    assert first.input_value() == "84"
    page.keyboard.press("Escape")
    page.locator("dialog").wait_for(state="detached")
    page.locator("#edit-scores").click()
    page.locator(".editor input").evaluate_all("(els) => els.forEach(el => el.value = '33.5')")
    submit.click()
    assert page.inner_text("#expected") == "33.5"
    assert page.inner_text("#ess") == "100.0%"
    page.locator("#reset").click()
    assert page.inner_text("#expected") == "78.4"
    for source, n in (("all", 80), ("men", 34), ("women", 46)):
        choose(page, "catalog", source)
        assert page.locator("[data-field]").count() == 4
        page.locator("#draw").click()
        _, rows = replay(page, source, n, "neural")
        assert rows[0]["field3"] == "2"
        page.locator('[data-field="2"]').select_option("0")
        centered = page.inner_text("#expected")
        for name in ["additive", "aware", "collapsed", "pooled"]:
            page.locator("#scorer").select_option(name)
            assert page.locator("[data-field]").first.is_disabled() == (
                name in ("pooled", "collapsed")
            )
            if name != "collapsed":
                assert centered == page.inner_text("#expected")
        choose(page, "view-mode", "matrix")
        assert page.locator(".heat tbody tr").count() == n
        choose(page, "view-mode", "flow")
    page.locator("#scorer").select_option("aware")
    page.locator('[data-field="0"]').select_option("3")
    _, rows = replay(page, "women", 46, "aware")
    assert all(r["field1"] == "3" for r in rows)
    page.locator("#language").click()
    assert page.locator("html").get_attribute("lang") == "zh-CN"
    assert page.locator('[data-field="0"]').input_value() == "3"
    assert "推荐" in page.inner_text("h1")
    page.locator("#language").click()


def study_checks(page):
    visit(page, "study")
    assert page.inner_text(".readout strong") == "−0.76"
    assert page.inner_text("#forest .flag small") == "[−2.23, +0.70]"
    assert page.inner_text("#retention .coral strong") == "90.60%"
    assert page.inner_text("#retention .retention:first-child strong") == "97.56%"
    assert page.inner_text("#link-estimates tbody tr:last-child td:first-of-type") == "−1.63"
    for panel in page.locator("details summary").all():
        panel.click()
    assert page.locator("#estimate-table tbody tr").count() == 7
    pairs = received(page, "download-contrasts", "contrasts")
    assert len(pairs) == 513
    for ref, count in [("uniform", 6), ("neural", 5)]:
        choose(page, "reference", ref)
        for b in (0.25, 1, 3, 9, 31):
            choose(page, "study-budget", b)
            for block in (5, 30, 120):
                choose(page, "blocks", block)
                title = f"neural@{b}-pooled@{b}" if ref == "neural" else f"pooled@{b}-uniform"
                row = next(
                    r for r in pairs if r["contrast"] == title and int(r["minutes"]) == block
                )
                visible = page.locator(".forest-line:not(.head)")
                assert visible.count() == count
                val = float(visible.first.locator("strong").inner_text().replace("−", "-"))
                assert abs(val - float(row["estimate"])) <= 0.005001
    for gap in (10, 100, 500, 50):
        choose(page, "window", gap)
        assert page.locator("#linkage-table tbody tr").count() == 3
        assert page.locator("#link-estimates tbody tr").count() == 3
    assert page.inner_text("#group-block") == "120-minute blocks, budget 3"
    assert "NaN" not in page.inner_text("main")


def limits_checks(page):
    visit(page, "limits")
    for position, text in [(0, "+16.50"), (50, "0.00"), (100, "−16.50")]:
        slider(page, "strength", position)
        assert page.locator("#truth-bars strong").all_text_contents() == ["+16.50", text]
    assert page.inner_text("#bound-now") == "33.01"
    slider(page, "sigma", 0.70)
    assert "excludes zero" in page.inner_text("#sign")
    slider(page, "sigma", 0.71)
    assert "sign change" in page.inner_text("#sign")
    for world in ("aligned", "competition", "additive"):
        choose(page, "world", world)
        for regime in ("independent", "repeated", "shared"):
            choose(page, "regime", regime)
            assert page.locator("#coverage-table .wide tbody tr").count() == 2
            assert "NaN" not in page.inner_text("#coverage-table")
    cells = page.locator("#coverage-table .wide tbody tr").first.locator("td").all_inner_texts()
    assert cells[2:4] == ["69.10%", "94.95%"], cells
    page.go_back()
    page.locator('main[data-page="study"]').wait_for()
    assert page.locator('#blocks [aria-pressed="true"]').get_attribute("data-value") == "120"


def layout(page):
    """Catch viewport overflow, duplicate ids, clipped buttons and unlabelled controls."""
    widths = [320, 360, 390, 500, 540, 685, 768, 821, 940, 1024, 1280, 1440]
    for lang in ["en", "zh-CN"]:
        visit(page, "lab")
        if page.locator("html").get_attribute("lang") != lang:
            page.locator("#language").click()
        for tab in ["toy", "all", "study", "limits"]:
            if tab in ("toy", "all"):
                choose(page, "catalog", tab)
            else:
                visit(page, tab)
            for width in widths:
                size(page, width)
                result = page.evaluate("""() => {
                    const errors = []
                    if (document.documentElement.scrollWidth > innerWidth + 1)
                        errors.push("viewport +" + (document.documentElement.scrollWidth-innerWidth))
                    if (/undefined|NaN|Infinity/.test(document.body.innerText))
                        errors.push("missing value")
                    const ids = [...document.querySelectorAll('[id]')].map(el => el.id)
                    if (ids.length !== new Set(ids).size) errors.push('duplicate ids')
                    for (const el of document.querySelectorAll('button, a, .chosen, .k-label, .segment, .map-head')) {
                        if (!el.getClientRects().length) continue
                        const bounds = el.getBoundingClientRect()
                        if ((el.clientWidth && el.scrollWidth > el.clientWidth+2)
                            || bounds.left < -1 || bounds.right > innerWidth+1)
                            errors.push(el.outerHTML.slice(0,85))
                        if (!el.textContent.trim() && !el.hasAttribute("aria-label"))
                            errors.push("name " + el.outerHTML.slice(0,64))
                    }
                    for (const el of document.querySelectorAll("input,select"))
                        if (!el.labels?.length && !el.getAttribute("aria-label"))
                            errors.push("label " + el.outerHTML.slice(0,64))
                    return errors
                }""")
                assert not result, (lang, tab, width, result)
    print(len(widths) * 8, "responsive layouts")


def run(args):
    with sync_playwright() as pw, address(args.file.resolve(), args.serve) as url:
        params = {"channel": "chrome"} if args.browser == "chrome" else {}
        engine = pw.chromium if params else getattr(pw, args.browser)
        browser = engine.launch(headless=True, **params)
        errors = []
        context = browser.new_context(viewport={"width": 1440, "height": 960})
        page = context.new_page()
        page.set_default_timeout(6000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)

        def local(route):
            if route.request.url.split("?")[0] == url and route.request.is_navigation_request():
                return route.continue_()
            errors.append(f"Unexpected request to {route.request.url[:100]}")
            return route.abort()

        context.route("**/*", local)
        try:
            page.goto(url)
            page.locator('body[data-ready="yes"]').wait_for()
            if args.out:
                args.out.mkdir(parents=True, exist_ok=True)
                gallery(page, args.out)
                size(page, 1440)
                page.goto(url + "?lang=en")
                page.locator('body[data-ready="yes"]').wait_for()
            if not args.screens_only:
                lab_checks(page)
                print("Lab and CSV replay")
                study_checks(page)
                print("Study controls and intervals")
                limits_checks(page)
                print("Interference and shared shocks")
                layout(page)
            print(args.browser, browser.version, "HTTP" if args.serve else "file")
        finally:
            browser.close()
            if errors:
                raise AssertionError(errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", type=Path, default=Path("docs/index.html"))
    p.add_argument("--out", type=Path)
    p.add_argument("--serve", action="store_true")
    p.add_argument("--screens-only", action="store_true")
    p.add_argument(
        "--browser", choices=["chromium", "chrome", "firefox", "webkit"], default="chromium"
    )
    run(p.parse_args())
