"""采集续传验收。依赖与 smoke_collect.py 相同，仅用临时浏览器配置及合成视频。"""
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Thread
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright

from smoke_collect import make_clip


@contextmanager
def session(chromium, profile, url):
    ctx = chromium.launch_persistent_context(str(profile), headless=True)
    errors = []
    try:
        page = ctx.pages[0]
        page.set_default_timeout(15000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        if url.startswith("http:"):
            # 只有选择器被替换。目录读写和句柄持久化走浏览器自己的隔离文件系统。
            page.add_init_script("""window.showDirectoryPicker = async () =>
                (await navigator.storage.getDirectory()).getDirectoryHandle('FinalRPS', {create:true})""")
        page.goto(url)
        yield page
        assert not errors, errors
    finally:
        ctx.close()


def ready(page, state, n):
    expect(page.locator("#storageBar")).to_have_attribute("data-state", state, timeout=15000)
    expect(page.locator("#total")).to_have_text(re.compile(rf"\D*{n}\D*"))


def add(page, clip, key, total, state="project"):
    group, label = key.split("/")
    page.click(f'[data-group="{group}"]')
    page.click(f'[data-label="{label}"]')
    page.fill("#count", "1")
    page.locator("#count").blur()
    page.set_input_files("#fileInput", clip)
    page.click("#addFrames")
    ready(page, state, total)
    page.click("#nextClip")


def gallery(page, key):
    page.click(f'[data-key="{key}"]')
    image = page.locator("#tiles img")
    expect(image).to_have_count(1)
    image.evaluate("img => img.decode()")
    assert image.evaluate("img => img.naturalWidth === 64 && img.naturalHeight === 64")
    page.keyboard.press("Escape")


def snapshot(page):
    return page.evaluate("""async () => {
      const files = {}
      async function visit(dir, prefix) {
        for await (const entry of dir.values()) {
          const path = prefix + entry.name
          if (entry.kind === 'directory') await visit(entry, path+'/')
          else files[path] = Array.from(new Uint8Array(await (await entry.getFile()).arrayBuffer()))
        }
      }
      await visit(await showDirectoryPicker(), '')
      return files
    }""")


def browser_backup_test(page, clip, root):
    # 从浏览器重启后保留的一张草稿续采，再试验不能直接写目录时的导出流程。
    for n, key in enumerate(("normal/paper", "normal/scissors", "hard/rock", "hard/paper", "hard/scissors"), 2):
        add(page, clip, key, n, "browser")
    page.click("#exportBtn")
    with page.expect_download() as download:
        page.click("#downloadZip")
    archive = root / "hidden.zip"
    download.value.save_as(archive)
    with ZipFile(archive) as z:
        z.extractall(root)
    page.reload()
    ready(page, "browser", 6)
    page.click("#exportBtn")
    sample = next((root / "hidden").rglob("*.webp"))
    content = sample.read_bytes()
    sample.write_bytes(b"invalid")
    page.set_input_files("#hiddenFiles", root / "hidden")
    expect(page.locator("#exportError")).to_be_visible()
    ready(page, "browser", 6)
    sample.write_bytes(content)
    page.set_input_files("#hiddenFiles", root / "hidden")
    expect(page.locator("#exportDialog")).to_be_hidden()
    page.reload()
    ready(page, "browser", 0)
    assert sample.read_bytes() == content


def project_test(open_page, clip):
    work = "outbox/collect-drafts/"
    with open_page() as page:
        ready(page, "browser", 0)
        add(page, clip, "normal/rock", 1, "browser")
        page.evaluate("""async () => {
          async function put(path, name, content) {
            let dir = await showDirectoryPicker()
            for (const part of path.split('/')) dir = await dir.getDirectoryHandle(part,{create:true})
            const stream = await (await dir.getFileHandle(name,{create:true})).createWritable()
            await stream.write(content)
            await stream.close()
          }
          const c = document.createElement('canvas')
          c.width = c.height = 64
          await put('hidden/hard/scissors','teacher.png',await new Promise(done=>c.toBlob(done)))
          await put('outbox/collect-drafts','keep.txt','leave untouched')
        }""")
        existing = snapshot(page)
        page.click("#connectProject")
        ready(page, "project", 2)
        staged = snapshot(page)
        assert len(staged) == 3 and any(path.startswith(work+"normal/rock/") for path in staged)
        page.click("#exportBtn")
        expect(page.locator("#writeFolder")).to_be_disabled()
        assert snapshot(page) == staged

    with open_page() as page:
        ready(page, "project", 2)
        gallery(page, "normal/rock")
        gallery(page, "hard/scissors")
        for n, key in enumerate(("normal/paper", "normal/scissors", "hard/rock", "hard/paper"), 3):
            add(page, clip, key, n)
        before = snapshot(page)
        drafts = {k: v for k, v in before.items() if k not in existing}
        assert len(drafts) == 5 and all(k.startswith(work) for k in drafts)
        page.evaluate("""() => {
          const proto = FileSystemWritableFileStream.prototype, write = proto.write
          let writes = 0
          proto.write = function(data) {
            if (++writes === 2) throw new Error('模拟写入中断')
            return write.call(this,data)
          }
        }""")
        page.click("#exportBtn")
        page.click("#writeFolder")
        expect(page.locator("#exportError")).to_be_visible()
        failed = snapshot(page)
        assert all(failed.get(k) == v for k, v in before.items()), "中断时草稿或原件发生变化"
        page.reload()
        ready(page, "project", 6)
        page.click("#exportBtn")
        page.click("#writeFolder")
        expect(page.locator("#exportDialog")).to_be_hidden()
        ready(page, "project", 6)
        expected = {**existing, **{"hidden/"+k[len(work):]: v for k, v in drafts.items()}}
        assert snapshot(page) == expected, "同步未完成、草稿未清理或原件被更改"
        page.reload()
        ready(page, "project", 6)
        gallery(page, "normal/rock")
        gallery(page, "hard/scissors")
        page.add_init_script("""FileSystemDirectoryHandle.prototype.queryPermission = async () => 'prompt'
            FileSystemDirectoryHandle.prototype.requestPermission = async () => 'granted'""")
        page.reload()
        expect(page.locator("#storageBar")).to_have_attribute("data-state", "blocked")
        page.click("#restoreProject")
        ready(page, "project", 6)
        assert snapshot(page) == expected


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, sync_playwright() as p:
        root = Path(tmp)
        site = root / "site"
        site.mkdir()
        html = site / "collect.html"
        copyfile(Path(__file__).resolve().parents[1] / html.name, html)
        video = root / "example.webm"
        make_clip(video)
        local = partial(session, p.chromium, root / "local-profile", html.as_uri())
        with local() as page:
            ready(page, "browser", 0)
            add(page, video, "normal/rock", 1, "browser")
            page.reload()
            ready(page, "browser", 1)
        with local() as page:
            ready(page, "browser", 1)
            gallery(page, "normal/rock")
            browser_backup_test(page, video, root)
        print("本地网页刷新、重启恢复和 ZIP 读回验证通过。")
        handler = partial(SimpleHTTPRequestHandler, directory=str(site))
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/collect.html"
                project_test(partial(session, p.chromium, root / "project-profile", url), video)
            finally:
                server.shutdown()
        print("草稿迁移、续采、配平检查、中断重试和核验后清理通过，原件保留。")
