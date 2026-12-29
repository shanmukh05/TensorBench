"""Headless Playwright renderer capturing desktop, animation frame-2, and mobile screenshots + JS errors."""

from __future__ import annotations

import base64
import time
from typing import Any
from urllib.parse import urlparse
from pathlib import Path

from harness.models_schema import BrowserRenderResult


async def _probe_controls(page: Any, probes: list[dict]) -> dict[str, bool]:
    results = {}
    for probe in probes:
        try:
            target = page.locator(probe["target"])
            before = await target.inner_text(timeout=1500)
            await page.locator(probe["click"]).click(timeout=1500)
            await page.wait_for_timeout(800)
            after = await target.inner_text(timeout=1500)
            results[probe["name"]] = before != after and all(
                str(value) in after for value in probe.get("contains", [])
            )
        except Exception:
            results[probe["name"]] = False
    return results


async def render_artifact_in_browser(
    html_path: Path,
    output_dir: Path,
    *,
    capture_frame2: bool = False,
    capture_mobile: bool = False,
    probes: list[dict] | None = None,
    viewport: tuple[int, int] = (1280, 800),
) -> BrowserRenderResult:
    """Open a generated HTML artifact in headless Chromium, capture screenshots, and collect JS errors."""
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        return BrowserRenderResult(
            rendered=False,
            error="Playwright not installed. Run `uv sync --extra browser && uv run playwright install chromium`.",
        )

    console_errors: list[str] = []
    page_errors: list[str] = []
    t0 = time.perf_counter()

    try:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                headless=True,
                args=["--use-gl=angle", "--enable-webgl", "--ignore-gpu-blocklist"],
            )
            context = await browser.new_context(
                viewport={"width": viewport[0], "height": viewport[1]}, service_workers="block"
            )
            # Keep artifacts off file:// and away from the Studio's own origin.
            url = "https://artifact.invalid/"
            allowed = {"cdnjs.cloudflare.com", "unpkg.com", "esm.sh", "fonts.googleapis.com", "fonts.gstatic.com"}

            async def route_artifact(route):
                request = route.request
                parsed = urlparse(request.url)
                if request.url == url and request.resource_type == "document":
                    await route.fulfill(path=html_path, content_type="text/html")
                elif (parsed.scheme == "https" and parsed.hostname in allowed and request.method == "GET"
                      and request.resource_type in {"script", "font", "stylesheet"}):
                    await route.continue_()
                else:
                    await route.abort()

            await context.route("**/*", route_artifact)
            page = await context.new_page()

            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on("pageerror", lambda exc: page_errors.append(str(exc)))

            await page.goto(url, wait_until="load", timeout=20000)
            await page.wait_for_timeout(1200)

            desktop_shot = output_dir / "screenshot_desktop.png"
            await page.screenshot(path=str(desktop_shot), full_page=False)

            frame2_name: str | None = None
            changed = None
            if capture_frame2:
                await page.wait_for_timeout(1400)
                frame2_shot = output_dir / "screenshot_frame2.png"
                await page.screenshot(path=str(frame2_shot), full_page=False)
                frame2_name = frame2_shot.name
                changed = desktop_shot.read_bytes() != frame2_shot.read_bytes()

            # Measure actual rendered pixels in a separate, trusted page.
            inspector = await context.new_page()
            non_blank = await inspector.evaluate(
                """async png => {
                    const img = new Image();
                    img.src = 'data:image/png;base64,' + png;
                    await img.decode();
                    const canvas = document.createElement('canvas');
                    const ctx = canvas.getContext('2d');
                    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                    const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
                    for (let i = 4; i < data.length; i += 4) {
                        if ([0,1,2].some(k => Math.abs(data[i+k]-data[k]) > 8)) return true;
                    }
                    return false;
                }""", base64.b64encode(desktop_shot.read_bytes()).decode("ascii")
            )
            await inspector.close()
            await page.bring_to_front()
            interactions = await _probe_controls(page, probes or [])
            mobile_name: str | None = None
            if capture_mobile:
                await page.set_viewport_size({"width": 390, "height": 844})
                await page.wait_for_timeout(450)
                mobile_shot = output_dir / "screenshot_mobile.png"
                await page.screenshot(path=str(mobile_shot), full_page=False)
                mobile_name = mobile_shot.name

            await browser.close()
            load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return BrowserRenderResult(
                rendered=True,
                screenshot_path=desktop_shot.name,
                frame2_screenshot_path=frame2_name,
                mobile_screenshot_path=mobile_name,
                console_errors=console_errors[:15],
                page_errors=page_errors[:15],
                non_blank=bool(non_blank),
                frame_changed=changed,
                interactions=interactions,
                load_time_ms=load_ms,
            )
    except Exception as exc:
        return BrowserRenderResult(
            rendered=False,
            console_errors=console_errors[:15],
            page_errors=page_errors[:15],
            error=f"Playwright render failed: {exc}",
        )
