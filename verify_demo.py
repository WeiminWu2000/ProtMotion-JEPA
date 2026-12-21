from common import *
from playwright.sync_api import sync_playwright
import os, re
from PIL import Image

pred = np.load("runs/predictions.npz")
cfg = read("protocol.yaml")
metrics = read("metrics.json")


def check_value(page, index, name):
    key = name + "42" if name in ("B", "C") else name
    expected = np.sqrt(
        np.square(pred[key][index].astype(float) - pred["truth"][index]).sum(1).mean()
    )
    actual = float(re.search(r"(\d+\.\d+) Å", page.inner_text("#error")).group(1))
    assert abs(actual - expected) < 0.000051, (actual, expected)
    coords = np.asarray(page.evaluate("Array.from(forecast)"))
    np.testing.assert_allclose(coords, pred[key][index].ravel(), rtol=0, atol=1e-5)


def run(browser, mobile):
    errors = []
    size = {"width": 390, "height": 844} if mobile else {"width": 1600, "height": 900}
    ctx = browser.new_context(
        viewport=size,
        has_touch=mobile,
        is_mobile=mobile,
        offline=True,
        reduced_motion="reduce" if mobile else "no-preference",
    )
    page = ctx.new_page()
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path("demo/index.html").resolve().as_uri())
    page.wait_for_function("document.querySelector('#path').options.length===20")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert page.evaluate("pathData.id") == cfg["example"]["path"]
    assert page.evaluate("origin") == cfg["example"]["t"]
    assert "Å" not in page.inner_text("#error")
    assert page.locator("#scores tr").count() == 4
    for v in ["B", "C", "persistence", "velocity"]:
        assert f"{metrics['scores'][v]['rmsd_A']:.4f}" in page.inner_text("#scores")
    i = int(
        np.flatnonzero(
            (pred["path"] == cfg["example"]["path"])
            & (pred["t"] == cfg["example"]["t"])
        )[0]
    )
    if mobile:
        page.locator("#reveal").tap()
    else:
        page.click("#reveal")
        page.screenshot(path="demo/still.png")
        assert Image.open("demo/still.png").size == (1600, 900)
    original = page.evaluate("[yaw,pitch,origin]")
    for method in ["C", "B", "velocity", "persistence"]:
        page.click(f'[data-m="{method}"]')
        assert page.evaluate("[yaw,pitch,origin]") == original
        check_value(page, i, method)
    page.locator("#view").scroll_into_view_if_needed()
    box = page.locator("#view").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    if mobile:
        cdp = ctx.new_cdp_session(page)
        for kind, points in [
            ("touchStart", [dict(x=x, y=y)]),
            ("touchMove", [dict(x=x + 60, y=y + 15)]),
            ("touchEnd", []),
        ]:
            cdp.send("Input.dispatchTouchEvent", dict(type=kind, touchPoints=points))
    else:
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 65, y + 20, steps=5)
        page.mouse.up()
    assert page.evaluate("yaw") != original[0]
    page.click("#reset")
    page.select_option("#path", "19")
    page.locator("#slider").press("End")
    assert page.evaluate("origin") == int(pred["t"][-1]) and "Å" not in page.inner_text(
        "#error"
    )
    page.click("#reveal")
    check_value(page, -1, "persistence")
    page.click("#play")
    page.click("#play")
    assert page.inner_text("#play") == "Resume"
    page.click("#play")
    page.wait_for_function("step===7 && timer===null")
    assert "Å" not in page.inner_text("#error")
    assert not errors, errors
    ctx.close()
    print("Passed offline browser checks", size)


def record(browser):
    ctx = browser.new_context(
        viewport={"width": 1440, "height": 900},
        offline=True,
        record_video_dir="cache",
        record_video_size={"width": 1440, "height": 900},
    )
    page = ctx.new_page()
    page.goto(Path("demo/index.html").resolve().as_uri())
    page.click("#play")
    page.wait_for_function("step===7 && timer===null")
    page.wait_for_timeout(800)
    page.click("#reveal")
    page.wait_for_timeout(1300)
    page.mouse.move(360, 370)
    page.mouse.down()
    page.mouse.move(495, 355, steps=65)
    page.mouse.up()
    page.wait_for_timeout(500)
    page.click('[data-m="B"]')
    page.wait_for_timeout(1100)
    page.click('[data-m="C"]')
    page.wait_for_timeout(1100)
    video = page.video
    ctx.close()
    video.path().replace("demo/walkthrough.webm")


with sync_playwright() as pw:
    opts = {}
    if os.getenv("CHROME"):
        opts["executable_path"] = os.environ["CHROME"]
    browser = pw.chromium.launch(**opts)
    print(browser.version)
    for mobile in [False, True]:
        run(browser, mobile)
    record(browser)
    browser.close()
