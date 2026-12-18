"""开发验收。需要可执行的 ffmpeg、Pillow 和 Playwright Chromium。只使用合成视频。"""
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image
from playwright.sync_api import expect, sync_playwright


def make_clip(dest):
    inputs = []
    for color in ("red", "0x00ff00", "blue"):
        inputs += ["-f", "lavfi", "-i", f"color=c={color}:s=320x180:r=15:d=2"]
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", *inputs,
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[out]", "-map", "[out]",
        "-c:v", "libvpx", "-g", "5", "-pix_fmt", "yuv420p", "-deadline", "realtime", str(dest)
    ], check=True)


def test_zip(archive):
    dirs = {f"hidden/{level}/{kind}/" for level in ("normal", "hard")
            for kind in ("rock", "paper", "scissors")}
    with ZipFile(archive) as z:
        assert z.testzip() is None, "ZIP CRC 校验失败"
        actual = {p.filename for p in z.infolist() if p.is_dir()}
        assert dirs <= actual, f"缺少目录 {dirs - actual}"
        files = [p.filename for p in z.infolist() if not p.is_dir()]
        assert len(files) == len(set(files)) == 20, files
        for name in files:
            assert Path(name).parent == Path("hidden/normal/rock") and name.endswith(".webp"), name
            with Image.open(BytesIO(z.read(name))) as img:
                assert img.format == "WEBP" and img.size == (64, 64), (name, img.format, img.size)
                r, g, b = img.convert("RGB").getextrema()
                assert r[1] < 30 and g[0] > 220 and b[1] < 30, (name, r, g, b)
    print("通过：6 个分类目录，普通组石头 20 张 64×64 WebP，全为中段绿色。")


def run(html, tmp):
    clip = tmp / "红绿蓝.webm"
    make_clip(clip)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(accept_downloads=True)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("dialog", lambda dlg: dlg.accept())
        try:
            page.goto(html.resolve().as_uri(), wait_until="networkidle")
            page.set_input_files("#fileInput", clip)
            add = page.locator("#addFrames")
            expect(add).to_be_enabled(timeout=30000)
            for selector, value in (("#trimStart", "2.2"), ("#trimEnd", "3.8")):
                field = page.locator(selector)
                expect(field).to_be_visible()
                field.fill(value)
                field.blur()
                assert float(field.input_value()) == float(value)
            expect(add).to_be_enabled(timeout=30000)
            add.click()
            page.locator("#exportBtn").click()
            with page.expect_download(timeout=30000) as download:
                page.locator("#downloadZip").click()
            archive = tmp / "hidden.zip"
            download.value.save_as(archive)
            assert not errors, errors
            test_zip(archive)
        except Exception:
            print("Browser errors:", errors, file=sys.stderr)
            print(page.locator("body").inner_text()[:2200], file=sys.stderr)
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "collect.html"
    with TemporaryDirectory() as folder:
        run(target, Path(folder))
