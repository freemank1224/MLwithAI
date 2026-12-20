"""本地启动器验收。与 smoke_collect.py 使用相同依赖，所有图片均在临时项目中生成。"""
from contextlib import contextmanager
from pathlib import Path
import re
from shutil import copyfile, copytree, ignore_patterns
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Timer

from PIL import Image
from playwright.sync_api import expect, sync_playwright

from smoke_collect import make_clip
from smoke_resume import add, gallery, ready


@contextmanager
def session(project, browser, total):
    command = [sys.executable, "-u", "-m", "arena.collector", "--no-browser", "--port", "0"]
    with subprocess.Popen(command, cwd=project, stdout=subprocess.PIPE, text=True) as process:
        # 不让启动异常导致测试无限等待读取第一行。
        timer = Timer(15, process.kill)
        timer.start()
        try:
            line = process.stdout.readline()
            timer.cancel()
            url = re.search(r"http://127\.0\.0\.1:\d+/", line)
            assert url, f"启动器没有返回本机网址：{line!r}"
            with browser.new_context() as context:
                page = context.new_page()
                page.set_default_timeout(15000)
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.on("console", lambda msg: errors.append(msg.text) if msg.text == "弹出了目录选择器" else None)
                page.add_init_script("""window.showDirectoryPicker = () => {
                    console.error("弹出了目录选择器")
                    throw new Error('本地启动器不应要求手动选择目录')
                }""")
                page.goto(url.group())
                ready(page, "project", total)
                expect(page.locator("#connectProject")).to_be_hidden()
                yield page
                assert not errors, errors
        finally:
            timer.cancel()
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


def contents(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def run(root, browser):
    source = Path(__file__).resolve().parents[1]
    project = root / "课程 项目" / "FinalRPS"
    copytree(source / "arena", project / "arena", ignore=ignore_patterns("__pycache__"))
    copyfile(source / "collect.html", project / "collect.html")
    clip = root / "example.webm"
    make_clip(clip)

    hidden = project / "hidden"
    drafts = project / "outbox" / "collect-drafts"
    original = hidden / "hard" / "scissors" / "教师原图.png"
    original.parent.mkdir(parents=True)
    Image.new("RGB", (64, 64), "yellow").save(original)
    existing = contents(hidden)
    drafts.mkdir(parents=True)
    (drafts / "keep.txt").write_text("keep")

    with session(project, browser, 1) as page:
        add(page, clip, "normal/rock", 2)
        assert len(list((drafts / "normal" / "rock").glob("*.webp"))) == 1
        page.reload()
        ready(page, "project", 2)
        gallery(page, "normal/rock")
        page.click("#exportBtn")
        expect(page.locator("#chooseFolder")).to_be_hidden()
        expect(page.locator("#writeFolder")).to_be_disabled()
        assert contents(hidden) == existing

    # 更换进程、端口和浏览器上下文，只能从项目自身的磁盘目录恢复进度。
    with session(project, browser, 2) as page:
        gallery(page, "hard/scissors")
        gallery(page, "normal/rock")
        for n, key in enumerate(("normal/paper", "normal/scissors", "hard/rock", "hard/paper"), 3):
            add(page, clip, key, n)
        expected = {path: data for path, data in contents(drafts).items() if path.suffix == ".webp"}
        assert len(expected) == 5 and contents(hidden) == existing
        page.click("#exportBtn")
        expect(page.locator("#chooseFolder")).to_be_hidden()
        page.click("#writeFolder")
        expect(page.locator("#exportDialog")).to_be_hidden()
        ready(page, "project", 6)
        assert contents(hidden) == {**existing, **expected}
        assert contents(drafts) == {Path("keep.txt"): b"keep"}
        page.reload()
        ready(page, "project", 6)
        gallery(page, "normal/rock")
        gallery(page, "hard/scissors")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, sync_playwright() as playwright:
        with playwright.chromium.launch(headless=True) as browser:
            run(Path(tmp), browser)
    print("自动关联、草稿落盘、刷新及重启恢复、六类同步和原件保护均通过。")
