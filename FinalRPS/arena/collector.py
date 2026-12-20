"""启动仅本机可用的手势采集台。项目目录由本文件的位置确定。"""
import argparse
import errno
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import webbrowser

from .collection_store import CollectionStore

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
PORT = 18765
MAX_REQUEST = 24 * 1024 * 1024


def project_id(root):
    return "FinalRPS-" + sha256(str(root.resolve()).encode()).hexdigest()


class CollectorServer(ThreadingHTTPServer):
    def __init__(self, root=ROOT, port=PORT):
        self.root = root.resolve()
        self.store = CollectionStore(self.root)
        self.token = secrets.token_urlsafe(32)
        super().__init__((HOST, port), Handler)
        self.address = f"{HOST}:{self.server_port}"
        self.origin = "http://" + self.address


class Handler(BaseHTTPRequestHandler):
    """只提供采集页面和四个固定的数据操作，不对外映射磁盘目录。"""

    def log_message(self, *args):
        pass

    def respond(self, status, body, mime="application/json"):
        if mime == "application/json":
            body = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != self.server.address:
            return self.respond(403, {"error": "仅允许本机访问。"})
        if self.path == "/project":
            return self.respond(200, project_id(self.server.root))
        if self.path not in ("/", "/collect.html"):
            return self.respond(404, {})
        html = (self.server.root / "collect.html").read_text(encoding="utf-8")
        html = html.replace("<!-- local-collector -->",
                            f'<meta name="rps-session" content="{self.server.token}">', 1)
        self.respond(200, html, "text/html")

    def do_POST(self):
        if (self.headers.get("Host") != self.server.address
                or self.headers.get("Origin") != self.server.origin
                or self.headers.get("X-RPS-Session") != self.server.token
                or self.headers.get_content_type() != "application/json"):
            return self.respond(403, {"error": "连接已失效。请重新打开采集台。"})
        store = self.server.store
        actions = {"/api/stage": store.stage, "/api/remove": store.remove,
                   "/api/publish": store.publish}
        if self.path != "/api/read" and self.path not in actions:
            return self.respond(404, {})
        try:
            size = int(self.headers.get("Content-Length", "-1"))
            if not 0 < size <= MAX_REQUEST:
                return self.respond(413, {"error": "请求大小不符合采集要求。"})
            items = json.loads(self.rfile.read(size))
            if not isinstance(items, list):
                raise ValueError("图片列表无效。")
            result = store.read() if self.path == "/api/read" else actions[self.path](items)
        except (ValueError, TypeError, RecursionError) as exc:
            return self.respond(400, {"error": str(exc)})
        except OSError:
            return self.respond(409, {"error": "无法读写项目目录。请检查磁盘空间和访问权限后重试。"})
        self.respond(200, result)


def already_running(port):
    conn = HTTPConnection(HOST, port, timeout=1)
    try:
        conn.request("GET", "/project")
        response = conn.getresponse()
        return response.status == 200 and json.loads(response.read(256)) == project_id(ROOT)
    except (OSError, HTTPException, ValueError):
        return False
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        server = CollectorServer(port=args.port)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        if already_running(args.port):
            url = f"http://{HOST}:{args.port}/"
            print(url, flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            return
        server = CollectorServer(port=0)
    with server:
        url = server.origin + "/"
        print(url, flush=True)
        print("已关联", ROOT, "\n采集期间请保留此窗口。按 Ctrl+C 关闭，已保存图片会保留。", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
