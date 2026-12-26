import json
from collections import Counter
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE if (PACKAGE / "dataset").is_dir() else PACKAGE.parents[1]


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nonempty(s):
    return isinstance(s, str) and bool(s.strip())


def validate(history, questions):
    require(isinstance(history, list) and len(history) == 192, "expected 192 turns")
    for pair in history:
        require(isinstance(pair, list) and len(pair) == 2 and all(map(nonempty, pair)),
                "expected two speakers")
    require(len({s for pair in history for s in pair}) == 384, "duplicate utterance")
    require(isinstance(questions, list) and len(questions) == 24, "expected 24 questions")
    for i, q in enumerate(questions, 1):
        require(isinstance(q, dict) and set(q) == {"id", "question", "dimension", "gold", "source"},
                "unexpected question schema")
        require(q["id"] == f"Q{i:02}" and type(q["source"]) is int and 1 <= q["source"] <= 192,
                "invalid id or source")
        require(all(nonempty(q[k]) for k in ("question", "dimension", "gold")), "empty field")
    require(len({q["question"] for q in questions}) == 24, "duplicate question")
    require(sorted(Counter(q["dimension"] for q in questions).values()) == [3]*8, "expected 8 × 3")


def load_dataset():
    history, questions = read("dataset/history"), read("dataset/questions")
    validate(history, questions)
    return history, questions
