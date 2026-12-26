import json
import os
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from emotion_bench.blind import blind, unblind
from emotion_bench.loader import load_dataset, read, validate
from emotion_bench.metrics import replay, summarize, validate_vote, verify_cost
from emotion_bench.runner import LexicalRecallAdapter, SlidingWindowAdapter, evaluate
from emotion_bench.verify_quotes import verify_quote
from scripts.verify_repo import scan


class Corpus(unittest.TestCase):
    def setUp(self):
        self.h, self.q = load_dataset()

    def test_size(self):
        self.assertEqual(len({x for p in self.h for x in p}), 384)
        self.assertEqual(len({q["dimension"] for q in self.q}), 8)

    def test_duplicate(self):
        self.h[0][1] = self.h[0][0]
        self.assertRaises(ValueError, validate, self.h, self.q)

    def test_private_field(self):
        self.q[0]["internal"] = True
        self.assertRaises(ValueError, validate, self.h, self.q)

    def test_dimension_balance(self):
        self.q[0]["dimension"] = self.q[-1]["dimension"]
        self.assertRaises(ValueError, validate, self.h, self.q)

    def test_bad_source(self):
        for n in (0, 193, True):
            self.q[0]["source"] = n
            self.assertRaises(ValueError, validate, self.h, self.q)

    def test_chalk(self):
        quote = "半截蓝粉笔。上次你塞进去说"
        self.assertTrue(verify_quote(self.h, quote, turn=13, speaker="许砚"))
        self.assertFalse(verify_quote(self.h, quote, turn=13, speaker="程葵"))
        self.assertFalse(verify_quote(self.h, quote.replace("你塞", "我塞"), turn=13, speaker="A"))
        self.assertTrue(verify_quote(self.h, "我出门前总往左袖口里摸一下", turn=13, speaker="U"))

    def test_exact_offset(self):
        pos = self.h[12][1].index("半截蓝粉笔")
        self.assertTrue(verify_quote(self.h, "半截蓝粉笔", f"[13A@{pos}]"))
        self.assertFalse(verify_quote(self.h, "半截蓝粉笔", f"[13A@{pos+1}]"))
        self.assertTrue(verify_quote(self.h, "我挑了六个", "[13U@0]"))

    def test_bad_reference(self):
        for ref in ("[0A@0]", "[193U@0]", "[1U@-1]", "[1X@0]", "1U@0"):
            self.assertFalse(verify_quote(self.h, "我", ref))
        self.assertFalse(verify_quote(self.h, "", "[1U@0]"))


class Evaluation(unittest.TestCase):
    def test_reversible(self):
        answers = {i: str(i) for i in range(1, 5)}
        seen = set()
        for i in range(1, 25):
            labels, mapping = blind(answers, f"Q{i:02}")
            self.assertEqual(set(labels), set("ABCD"))
            self.assertEqual(unblind(labels, mapping), answers)
            seen.add(tuple(mapping.values()))
        self.assertGreater(len(seen), 8)

    def test_stable(self):
        self.assertEqual(blind({"x": 1, "y": 2}, "Q01"), blind({"y": 2, "x": 1}, "Q01"))

    def test_missing_label(self):
        self.assertRaises(ValueError, unblind, {"A": 1}, {"A": 2, "B": 3})

    def test_invalid_vote(self):
        for value in (True, 2.0, -1, 3, "1"):
            self.assertRaises(ValueError, validate_vote, {"score": value, "why": "理由"})

    def test_bias(self):
        stats, variants = replay()
        self.assertEqual([z["source"] for z in stats.values()], [7, 11, 13, 13])
        self.assertEqual([z["fact"] for z in stats.values()], [13, 17, 17, 15])
        self.assertEqual([z["emotion"] for z in stats.values()], [8, 17, 15, 15])
        self.assertEqual(list(variants.values()), [4, 5, 6])
        self.assertAlmostEqual(stats[2]["score"], 790/96)

    def test_matrix(self):
        stats, _ = replay()
        self.assertEqual(stats[2]["matrix"]["情绪余韵"], (0, 1))
        for z in stats.values():
            self.assertEqual(list(map(sum, zip(*z["matrix"].values()))), [z["fact"], z["emotion"]])

    def test_visibility(self):
        stats, _ = replay()
        self.assertEqual([(z["stored"], z["requested"]) for z in stats.values()],
                         [(24, 18), (11, 24), (18, 21), (24, 21)])
        v = next(r for r in read("snapshots/visibility") if r["scheme"] == 4 and r["id"] == "Q23")
        self.assertTrue(v["stored"])
        self.assertFalse(v["requested"])

    def test_duplicate_row(self):
        rows = read("snapshots/benchmark")["rows"]
        rows[-1] = rows[0]
        self.assertRaises(ValueError, summarize, rows, load_dataset()[1], range(1, 5))

    def test_prefix_bound(self):
        cost = read("snapshots/costs")[0]
        cost["detail"][0][1] = 1
        cost["detail"][1][1] -= 1
        self.assertRaisesRegex(ValueError, "prefix", verify_cost, cost)

    def test_maintenance_included(self):
        cost = read("snapshots/costs")[2]
        cost["warmPeak"] -= cost["maintenance"]["peak"]
        self.assertRaisesRegex(ValueError, "warmPeak", verify_cost, cost)

    def test_url_is_not_a_drive(self):
        self.assertFalse(scan("http://localhost"))
        self.assertTrue(scan("C" + ":/example"))

    def test_gate(self):
        for example in ("/" + "Users" + "/example", "sk-" + "x"*30, "memory" + "Organizer",
                        "abc" + "@example.org", "138" + "0"*8):
            self.assertTrue(scan(example))


class Adapters(unittest.TestCase):
    history = [["蓝粉笔", "在这里"], ["山路", "很远"], ["雨", "伞"]]

    def test_window(self):
        self.assertEqual(SlidingWindowAdapter(1).context(self.history, ""), "[3U] 雨\n[3A] 伞")

    def test_recall(self):
        self.assertEqual(LexicalRecallAdapter(1, 1).context(self.history, "粉笔在哪"),
                         "[1U] 蓝粉笔\n[1A] 在这里\n[3U] 雨\n[3A] 伞")

    def test_no_match(self):
        self.assertEqual(LexicalRecallAdapter(1).context(self.history, "路"),
                         SlidingWindowAdapter(1).context(self.history, "路"))

    def test_incomplete_judge(self):
        with self.assertRaisesRegex(ValueError, "ballot"):
            evaluate({"a": SlidingWindowAdapter()}, lambda *_: "{}")

    def test_offline(self):
        report = cli("--offline")
        for item in ("离线校验通过", "全覆盖增量账本", "单出处", "百轮成本", "中段", "8.2292"):
            self.assertIn(item, report)

    def test_online_http(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = data["messages"][1]["content"]
                requests.append((self.path, self.headers.get("Authorization"), data["model"], prompt))
                content = "答复"
                if prompt.startswith("{"):
                    content = json.dumps({k: dict(score=2, why="符合") for k in "AB"})
                body = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

        with HTTPServer(("localhost", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                report = cli("--online", OPENAI_BASE_URL=f"http://localhost:{server.server_port}/v1/",
                             OPENAI_MODEL="test", OPENAI_API_KEY="fixture")
            finally:
                server.shutdown()
                worker.join()
        self.assertIn("| lexical | 24 | 24 | 10.0000 |", report)
        self.assertEqual(len(requests), 120)
        questions = load_dataset()[1]
        for i, (_, _, _, prompt) in enumerate(requests):
            self.assertEqual(requests[i][:3], ("/v1/chat/completions", "Bearer fixture", "test"))
            q = questions[i//5]
            if i%5 < 2:
                self.assertNotIn(q["gold"], prompt)
                self.assertTrue(prompt.endswith(q["question"]))
            else:
                task = json.loads(prompt)
                self.assertEqual(task["匿名回答"], {"A": "答复", "B": "答复"})
                self.assertEqual("金标" in task, i%5 != 4)
                self.assertEqual("[192A]" in task["证据"], i%5 == 3)


def cli(mode, **env):
    return subprocess.check_output([sys.executable, "-m", "emotion_bench", mode],
                                   cwd=ROOT, text=True,
                                   env={**os.environ, "PYTHONPATH": "src", "NO_PROXY": "*", **env})


if __name__ == "__main__":
    unittest.main()
