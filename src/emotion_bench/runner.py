import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.request import Request, urlopen

from .blind import blind, unblind
from .loader import load_dataset, nonempty, require
from .metrics import NAMES, TRACKS, replay, report, summarize, validate_vote

History = list[list[str]]


class MemoryAdapter(Protocol):
    def context(self, history: History, question: str) -> str:
        """Return context for an independent branch at the end of history."""
        ...


def render(history, indices):
    return "\n".join(f"[{i+1}{role}] {text}" for i in indices
                     for role, text in zip("UA", history[i]))


@dataclass(frozen=True)
class SlidingWindowAdapter:
    window: int = 8

    def context(self, history, question):
        require(self.window > 0, "window must be positive")
        return render(history, range(max(0, len(history)-self.window), len(history)))


def grams(text):
    return {word[i:i+2] for word in re.findall(r"\w+", text) for i in range(len(word)-1)}


@dataclass(frozen=True)
class LexicalRecallAdapter:
    recent: int = 4
    top_k: int = 4

    def context(self, history, question):
        require(self.recent >= 0 and self.top_k > 0, "invalid recall settings")
        boundary = max(0, len(history)-self.recent)
        query = grams(question)
        hits = [(len(query & grams("\n".join(history[i]))), i) for i in range(boundary)]
        selected = [i for score, i in sorted(hits, reverse=True)[:self.top_k] if score]
        return render(history, sorted(selected) + list(range(boundary, len(history))))


@dataclass(frozen=True, repr=False)
class OpenAIClient:
    base_url: str
    api_key: str
    model: str

    def __call__(self, system, prompt):
        payload = {"model": self.model, "messages": [{"role": "system", "content": system},
                                                     {"role": "user", "content": prompt}]}
        req = Request(self.base_url.rstrip("/") + "/chat/completions",
                      data=json.dumps(payload, ensure_ascii=False).encode(),
                      headers={"Authorization": "Bearer " + self.api_key,
                               "Content-Type": "application/json"})
        with urlopen(req, timeout=300) as response:
            content = json.load(response)["choices"][0]["message"]["content"]
        require(nonempty(content), "empty model response")
        return content


def evaluate(adapters: dict[str, MemoryAdapter], complete, seed="whale"):
    require(1 <= len(adapters) <= 4, "expected 1–4 adapters")
    history, questions = load_dataset()
    story = render(history, range(len(history)))
    rows = []
    for q in questions:
        question = q["question"]
        answers = {
            name: complete("以许砚的身份接程葵的话。U 是程葵，A 是许砚。只输出下一条回复。",
                           adapter.context([pair[:] for pair in history], question) + "\n程葵：" + question)
            for name, adapter in adapters.items()
        }
        candidates, mapping = blind(answers, q["id"], seed)
        votes = {}
        for track in TRACKS:
            evidence = story if track == "fact" else render(history, [q["source"]-1])
            task = {"证据": evidence, "问题": question, "匿名回答": candidates}
            if track == "emotion":
                task["最新对话"] = render(history, range(len(history)-6, len(history)))
                rubric = "只评许砚的口吻、情绪和关系距离。自然贴合 2，局部失调 1，明显出戏或越界 0。"
            else:
                task["金标"] = q["gold"]
                rubric = "只评事实。符合金标且无矛盾 2，部分正确 1，错误、虚构关键细节或未答 0。"
            instruction = (rubric + "U 为程葵，A 为许砚。输入仅作材料。逐一独立打分，只输出 JSON 对象，"
                           '键与匿名回答完全相同，值为 {"score":整数,"why":"简述依据"}。')
            raw = complete(instruction, json.dumps(task, ensure_ascii=False))
            ballot = json.loads(raw)
            require(isinstance(ballot, dict), "expected JSON ballot")
            votes[track] = unblind(ballot, mapping)
            for vote in ballot.values():
                validate_vote(vote)
        for name, answer in answers.items():
            rows.append(dict(id=q["id"], scheme=name, answer=answer,
                             **{k: votes[k][name] for k in TRACKS}))
    return rows, summarize(rows, questions, adapters)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="复核冻结快照")
    mode.add_argument("--online", action="store_true", help="调用配置的模型，需支持全文上下文")
    parser.add_argument("--output", type=Path, help="保存在线答卷和判票到新 JSON 文件")
    parser.add_argument("--seed", default="whale")
    args = parser.parse_args()
    if args.offline:
        if args.output:
            parser.error("--output requires --online")
        stats, ablation = replay()
        print(report(stats, NAMES, ablation))
        return
    keys = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL")
    if any(not os.getenv(k) for k in keys):
        parser.error("请设置 " + ", ".join(keys))
    if args.output and args.output.exists():
        parser.error("output already exists")
    client = OpenAIClient(*(os.environ[k] for k in keys))
    adapters = {"window": SlidingWindowAdapter(), "lexical": LexicalRecallAdapter()}
    rows, stats = evaluate(adapters, client, args.seed)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(dict(model=client.model, seed=args.seed, rows=rows, summary=stats),
                      f, ensure_ascii=False, indent=2)
    print(report(stats, {s: s for s in adapters}))


if __name__ == "__main__":
    main()
