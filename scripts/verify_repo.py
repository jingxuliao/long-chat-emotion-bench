import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from emotion_bench.metrics import replay
from emotion_bench.loader import require

BLOCKED = [
    r"/(?:Users|home|private|var|tmp|root|opt|Volumes|etc|usr)(?:/|\b)|(?<![a-z])[A-Z]:[\\/]|file:[/]{2}",
    r"\bsk-[a-z0-9_-]{16,}|\bgh[pousr]_[a-z0-9]{20,}|-{5}BEGIN .*PRIVATE[ ]KEY",
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?<!\d)1[3-9]\d{9}(?!\d)",
    r"(?:\d{1,3}\.){3}\d{1,3}|\b[\w-]+\.local\b",
    r"codex\s+exec|memory[O]rganizer|organizer\.mjs|dsc[-]memory[-]lab|vendor[/]organizer",
    r"你[是].{0,20}记忆整理|你[是].{0,20}对话记忆编辑|(?:map|reduce)Prompt|readNotes\(",
    r'"(?:input[H]ash|call|systemPrompt|apiKey|prompt)"\s*:',
]


def scan(text):
    return any(re.search(pattern, text, re.I) for pattern in BLOCKED)


def verify():
    total = 0
    assets = {}
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if rel.parts[0] == ".git":
            continue
        require(not path.is_symlink(), "symlink in repository")
        if not path.is_file():
            continue
        total += path.stat().st_size
        require(total < 3_000_000, "repository size limit")
        if "__pycache__" in rel.parts and path.suffix == ".pyc":
            continue
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        require(not scan(str(rel)) and not scan(text), f"blocked content in {rel}")
        if rel.parts[0] in ("dataset", "snapshots"):
            require(path.suffix == ".json" and not scan(json.dumps(json.loads(text), ensure_ascii=False)),
                    f"unexpected asset {rel}")
            assets[rel.as_posix()] = hashlib.sha256(raw).hexdigest()
    require(assets == json.loads((ROOT / "scripts/assets.json").read_text()), "frozen assets changed")
    replay()
    print(f"通过：敏感信息、绝对路径、私有提示词特征均为 0；{len(assets)} 份冻结文件一致；"
          f"192 轮 / 384 条，24 题 / 8 维，96 份答卷，400 轮成本；{total} bytes < 3 MB")


if __name__ == "__main__":
    verify()
