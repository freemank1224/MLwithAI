"""模拟 GitHub 文件读写和并发冲突，无需账号、网络或学生数据。"""
from base64 import b64decode, encodebytes
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import unittest
from unittest.mock import Mock, call, patch

from arena import registry

BASE = f"repos/{registry.UPSTREAM}"
RECORD = f"{BASE}/contents/records/RPS-S01.json"
REPORT = f"{BASE}/contents/FinalRPS/results/reports/RPS-S01.md"


def file(raw=b"old", sha="a" * 40):
    return {"sha": sha, "size": len(raw), "type": "file", "encoding": "base64",
            "content": encodebytes(raw).decode("ascii")}


class RegistryTests(unittest.TestCase):
    def setUp(self):
        api = patch.object(registry, "_api")
        self.api = api.start()
        self.addCleanup(api.stop)
        delay = patch.object(registry, "sleep")
        delay.start()
        self.addCleanup(delay.stop)

    def test_create_without_sha_never_overwrites_and_does_not_log_content(self):
        output = StringIO()
        self.api.side_effect = [{}, RuntimeError("HTTP 422")]
        with redirect_stdout(output), redirect_stderr(output):
            registry.create("s01", b"private")
            with self.assertRaises(RuntimeError):
                registry.create("S01", b"replacement")
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(self.api.call_count, 2)
        for req in self.api.call_args_list:
            self.assertEqual((req.args[0], req.kwargs), (RECORD, {"method": "PUT"}))
            self.assertEqual(set(req.args[1]), {"branch", "message", "content"})
            self.assertEqual(req.args[1]["branch"], "codex/rps-records")
        self.assertEqual(b64decode(self.api.call_args_list[0].args[1]["content"]), b"private")

    def test_read_large_blob_pins_exact_version(self):
        raw = b"x" * (1024 * 1024 + 1)
        blob = file(raw)
        metadata = dict(blob, content="", encoding="none")
        self.api.side_effect = [metadata, blob]
        self.assertEqual(registry.read("s01"), (raw, blob["sha"]))
        self.assertEqual(self.api.call_args_list, [call(RECORD + "?ref=codex/rps-records"),
                                                  call(f"{BASE}/git/blobs/{blob['sha']}")])
        for wrong in ({"sha": "b" * 40}, {"size": 1}):
            self.api.side_effect = [metadata, dict(blob, **wrong)]
            with self.assertRaises(ValueError):
                registry.read("S01")

    def test_invalid_records_are_not_read_or_written(self):
        for bad in ("../x", "", "id?ref=main"):
            with self.assertRaises(ValueError):
                registry.create(bad, b"x")
        for bad in (b"", "text", b"x" * (8 * 1024 * 1024 + 1)):
            with self.assertRaises(ValueError):
                registry.create("S01", bad)
        self.api.assert_not_called()
        for invalid in ([], dict(file(), type="symlink"), dict(file(), mode="120000"),
                        dict(file(), target="other"), dict(file(), type="dir"),
                        dict(file(), submodule_git_url="other"), dict(file(), sha="../../HEAD"),
                        dict(file(), encoding="raw"), dict(file(), size=90),
                        dict(file(), size=8 * 1024 * 1024 + 1), dict(file(), content="!")):
            self.api.return_value = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                registry.read("s01")

    def test_conflict_recomputes_changes_from_latest_bytes_and_sha(self):
        first, second = file(), file(b"other", "b" * 40)
        self.api.side_effect = [first, RuntimeError("HTTP 409"), second, {}]
        transform = Mock(side_effect=lambda raw: (raw + b"+1", raw))
        self.assertEqual(registry.update("s01", transform), b"other")
        self.assertEqual(transform.call_args_list, [call(b"old"), call(b"other")])
        read1, write1, read2, write2 = self.api.call_args_list
        self.assertEqual(read1, read2)
        for write, data, expected in ((write1, first, b"old+1"), (write2, second, b"other+1")):
            endpoint, body = write.args
            self.assertEqual((endpoint, write.kwargs), (RECORD, {"method": "PUT"}))
            self.assertEqual((body["branch"], body["sha"]), ("codex/rps-records", data["sha"]))
            self.assertEqual(b64decode(body["content"]), expected)

    def test_lost_acknowledgement_or_racing_duplicate_only_writes_once(self):
        self.api.side_effect = [TimeoutError(), file(), TimeoutError(), file(b"done", "b" * 40)]
        transform = Mock(side_effect=[(b"done", "first"), (None, "receipt")])
        self.assertEqual(registry.update("s01", transform), "receipt")
        self.assertEqual(transform.call_args_list, [call(b"old"), call(b"done")])
        self.assertEqual(sum(c.kwargs.get("method") == "PUT" for c in self.api.call_args_list), 1)

    def test_bounded_retries_and_no_retry_for_missing_registration_or_business_error(self):
        transform = Mock(return_value=(b"new", "ok"))
        self.api.side_effect = [file(), RuntimeError("HTTP 409")] * 5
        with self.assertRaisesRegex(RuntimeError, "409"):
            registry.update("s01", transform)
        self.assertEqual(transform.call_count, 5)
        self.api.reset_mock()
        self.api.side_effect = [registry._NotFound(), file()]
        with self.assertRaises(registry._NotFound):
            registry.update("s01", transform)
        failure = Mock(side_effect=RuntimeError("evaluation"))
        with self.assertRaisesRegex(RuntimeError, "evaluation"):
            registry.update("s01", failure)
        self.assertEqual(self.api.call_count, 2)
        failure.assert_called_once_with(b"old")

    def test_publish_create_only_on_main_is_idempotent(self):
        self.api.side_effect = [registry._NotFound(), {}, file(b"best"), file(b"best")]
        registry.publish("s01", b"best")
        registry.publish("S01", b"best")
        with self.assertRaises(ValueError):
            registry.publish("s01", b"different")
        get1, write, get2, get3 = self.api.call_args_list
        self.assertEqual([get1, get2, get3], [call(REPORT + "?ref=main")] * 3)
        self.assertEqual((write.args[0], write.kwargs), (REPORT, {"method": "PUT"}))
        self.assertEqual(write.args[1]["branch"], "main")
        self.assertEqual(b64decode(write.args[1]["content"]), b"best")
        self.assertNotIn("sha", write.args[1])

    def test_concurrent_publish_never_changes_existing_report(self):
        for payload in (b"same", b"other"):
            self.api.reset_mock()
            self.api.side_effect = [registry._NotFound(), RuntimeError("HTTP 409"), file(payload)]
            if payload == b"same":
                registry.publish("S01", b"same")
            else:
                with self.assertRaises(ValueError):
                    registry.publish("S01", b"same")
            self.assertEqual(self.api.call_count, 3)
            self.assertEqual(self.api.call_args, call(REPORT + "?ref=main"))
