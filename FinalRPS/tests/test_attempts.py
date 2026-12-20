"""仅在内存中检验教师端账本，无需教师数据或网络。"""
from datetime import datetime, timezone
from hashlib import sha256
import json
import unittest

from arena.attempts import authorize, authorize_digest, best, issue, record, record_digest


def report(speed=15, hidden=20):
    return {"student_id": "s1", "model_sha256": "a" * 64, "created_utc": "2001-01-01T00:00:00.000000Z",
            "hidden": {"status": "ok"}, "score": {"personal_points": 60, "speed_points": speed,
            "penalty": 0, "hidden_points": hidden, "total": round(60 + speed + hidden, 2)}}


class AttemptsTests(unittest.TestCase):
    def setUp(self):
        self.state, self.codes = issue("s1", "Test-User")

    def request(self, slot=0):
        return self.state, "S1", "test-user", self.codes[slot], f"{slot:064x}"

    def digest_request(self, slot=0):
        state, student, login, code, request_id = self.request(slot)
        return state, student, login, sha256(code.encode("ascii")).hexdigest(), request_id

    def test_credential_digest_and_plain_code_use_same_slot(self):
        args = self.digest_request()
        for invalid in (self.codes[0], "a" * 63, "A" * 64, "f" * 64, None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                authorize_digest(*args[:3], invalid, args[-1])
        self.assertIsNone(authorize_digest(*args))
        entry = record_digest(*args, report())
        self.assertEqual(entry["code_index"], 0)
        self.assertEqual(authorize(*self.request()), entry)
        self.assertEqual(record(*self.request(), report()), entry)
        with self.assertRaises(ValueError):
            record_digest(*args[:-1], "e" * 64, report())
        self.assertEqual(len(self.state["entries"]), 1)

    def test_closed_ledger_only_returns_authenticated_replays(self):
        self.state["closed_utc"] = None
        entry = record(*self.request(), report())
        self.state["closed_utc"] = entry["created_utc"]
        self.assertEqual(authorize_digest(*self.digest_request()), entry)
        self.assertEqual(record_digest(*self.digest_request(), report()), entry)
        with self.assertRaises(ValueError):
            record_digest(*self.digest_request(1), report())
        with self.assertRaises(ValueError):
            authorize(*self.request(1))
        with self.assertRaises(ValueError):
            authorize_digest(*self.digest_request(1)[:-1], self.request()[-1])
        with self.assertRaises(ValueError):
            authorize_digest(self.state, "s1", "other", *self.digest_request()[3:])
        self.assertEqual(len(self.state["entries"]), 1)

    def test_only_correct_identity_and_code_can_authorize(self):
        self.assertEqual((self.state["student_id"], self.state["login"]), ("S1", "test-user"))
        self.assertEqual(len(self.codes), 5)
        self.assertEqual(len(set(self.codes)), 5)
        for code in self.codes:
            self.assertNotIn(code, json.dumps(self.state))
        self.assertIsNone(best(self.state))
        self.assertIsNone(authorize(*self.request()))
        self.assertIsNone(authorize(*self.request()))
        for index, invalid in [(1, "S2"), (2, "other"), (3, "x" * 24), (3, None),
                               (4, "X" * 64), (4, "a" * 63)]:
            args = list(self.request())
            args[index] = invalid
            with self.subTest(field=index), self.assertRaises(ValueError):
                authorize(*args)
        for code, login in [("demo", "alice"), ("../S", "alice"), ("S1", "a@b")]:
            with self.assertRaises(ValueError):
                issue(code, login)
        self.assertEqual(self.state["entries"], [])

    def test_server_timestamp_and_retries_survive_reload(self):
        supplied = report()
        before = datetime.now(timezone.utc)
        entry = record(*self.request(3), supplied)
        instant = datetime.strptime(entry["created_utc"], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)
        self.assertLessEqual(before, instant)
        self.assertLessEqual(instant, datetime.now(timezone.utc))
        self.assertEqual(entry["report"]["created_utc"], entry["created_utc"])
        self.assertNotEqual(entry["created_utc"], supplied["created_utc"])
        supplied["score"]["total"] = 1
        self.assertEqual(entry["report"]["score"]["total"], 95)
        self.state = json.loads(json.dumps(self.state))
        self.assertEqual(authorize(*self.request(3)), entry)
        self.assertEqual(record(*self.request(3), report()), entry)
        with self.assertRaises(ValueError):
            authorize(*self.request(3)[:-1], "b" * 64)
        with self.assertRaises(ValueError):
            authorize(*self.request(1)[:-1], self.request(3)[-1])
        self.assertEqual(len(self.state["entries"]), 1)

    def test_unqualified_failed_or_inconsistent_report_does_not_consume_code(self):
        invalid = [dict(report(), student_id="s2"), dict(report(), model_sha256="x"),
                   dict(report(), hidden={"status": "pending"})]
        for key, value in [("personal_points", 61), ("speed_points", 16), ("total", 96),
                           ("hidden_points", -1), ("hidden_points", 26), ("total", float("nan")),
                           ("hidden_points", True), ("penalty", -1)]:
            data = report()
            data["score"][key] = value
            invalid.append(data)
        below = report(0)
        below["score"].update(personal_points=59.99, total=79.99)
        for data in [*invalid, below]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                record(*self.request(), data)
            self.assertIsNone(authorize(*self.request()))
        entry = record(*self.request(), report(0, 0))
        self.assertEqual((entry["attempt"], entry["personal_points"], entry["total"]), (1, 60, 60))

    def test_five_attempts_best_complete_report_first_tie_wins(self):
        for i, (speed, hidden) in enumerate([(15, 12), (10, 22), (0, 25), (12, 20), (15, 0)]):
            data = dict(report(speed, hidden), model_sha256=f"{i:064x}")
            entry = record(*self.request(i), data)
            self.assertEqual(entry["attempt"], i + 1)
        winner = best(self.state)
        self.assertEqual((winner["attempt"], winner["personal_points"], winner["hidden_points"],
                          winner["total"], winner["model_sha256"]), (2, 70, 22, 92, f"{1:064x}"))
        with self.assertRaisesRegex(ValueError, "5"):
            record(*self.request()[:-1], "f" * 64, report(15, 25))
        self.assertEqual(record(*self.request(1), report(10, 22)), winner)
        self.assertEqual(len(self.state["entries"]), 5)
