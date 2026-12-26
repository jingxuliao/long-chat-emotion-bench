from math import isclose

from .loader import load_dataset, nonempty, read, require

NAMES = {1: "本地前情＋检索", 2: "深度整理", 3: "情绪分层＋冻结卡", 4: "全覆盖增量账本"}
TRACKS = ("sourceOnlyFact", "fact", "emotion")


def validate_vote(v):
    require(isinstance(v, dict) and set(v) == {"score", "why"} and
            type(v["score"]) is int and v["score"] in range(3) and nonempty(v["why"]),
            "invalid judge vote")


def index(rows, schemes, questions):
    expected = {(s, q["id"]) for s in schemes for q in questions}
    result = {(r["scheme"], r["id"]): r for r in rows}
    require(len(result) == len(rows) and set(result) == expected, "missing or duplicate result")
    return result


def summarize(rows, questions, schemes):
    records = index(rows, schemes, questions)
    dims = list(dict.fromkeys(q["dimension"] for q in questions))
    summary = {}
    for s in schemes:
        group = [records[s, q["id"]] for q in questions]
        for row in group:
            require(nonempty(row["answer"]), "empty answer")
            for k in TRACKS:
                validate_vote(row[k])
        source, fact, emotion = [sum(r[k]["score"] == 2 for r in group) for k in TRACKS]
        total = sum(r[k]["score"] for r in group for k in ("fact", "emotion"))
        matrix = {
            d: tuple(sum(r[k]["score"] == 2 for r, q in zip(group, questions)
                         if q["dimension"] == d) for k in ("fact", "emotion"))
            for d in dims
        }
        summary[s] = dict(source=source, fact=fact, emotion=emotion,
                          score=10*total/(4*len(group)), matrix=matrix)
    return summary


def charge(tokens, prefix, output):
    return (2*(tokens-prefix) + .04*prefix + 8*output) / 1_000_000


def verify_cost(c):
    detail = c["detail"]
    require(len(detail) == 100, "expected 100 rounds")
    previous = 0
    for tokens, prefix, output in detail:
        require(all(type(n) is int and n >= 0 for n in (tokens, prefix, output))
                and tokens and output and prefix <= min(tokens, previous), "invalid prefix")
        previous = tokens + output
    inputs, hits, outputs = map(sum, zip(*detail))
    require([inputs, hits, outputs] == [c[k] for k in ("input", "prefix", "output")],
            "token total mismatch")
    for k in ("init", "maintenance"):
        job = c[k]
        require(all(type(job[t]) is int and job[t] >= 0 for t in ("jobs", "input", "output"))
                and isclose(job["peak"], charge(job["input"], 0, job["output"])), "job cost")
    warm = charge(inputs, hits, outputs) + c["maintenance"]["peak"]
    cold = charge(inputs, 0, outputs) + c["maintenance"]["peak"]
    for k, v in dict(warmPeak=warm, coldPeak=cold, warmOffPeak=warm/2, ratio=hits/inputs).items():
        require(isclose(v, c[k], rel_tol=1e-12), k)


def replay():
    _, questions = load_dataset()
    bench = read("snapshots/benchmark")
    rows = bench["rows"]
    stats = summarize(rows, questions, NAMES)
    facts = index(read("snapshots/fullfacts"), NAMES, questions)
    visibility = index(read("snapshots/visibility"), NAMES, questions)
    for r in rows:
        key = r["scheme"], r["id"]
        require(r["fact"] == {k: facts[key][k] for k in ("score", "why")}, "full judge mismatch")
        v = visibility[key]
        require(nonempty(v["literal"]) and isinstance(v["layers"], list)
                and set(v["layers"]) <= {"excerpt", "notes", "recent", "static", "recall"}
                and type(v["stored"]) is bool and type(v["exactTurnAnySide"]) is bool
                and v["requested"] is bool(v["layers"]), "invalid visibility")
    costs = read("snapshots/costs")
    require([c["scheme"] for c in costs] == list(NAMES) and len(bench["summary"]) == 4,
            "strategy mismatch")
    for s, c, ref in zip(NAMES, costs, bench["summary"]):
        verify_cost(c)
        z = stats[s]
        require(ref == dict(scheme=s, factFull=z["fact"], emotionFull=z["emotion"],
                            scoreOutOfTen=z["score"]), "score mismatch")
        vs = [visibility[s, q["id"]] for q in questions]
        z.update(stored=sum(v["stored"] for v in vs), requested=sum(v["requested"] for v in vs),
                 cost=c)
    require([z["source"] for z in stats.values()] == [7, 11, 13, 13] and
            [z["fact"] for z in stats.values()] == [13, 17, 17, 15], "judge totals")
    ablation = read("snapshots/ablation")
    require([r["id"] for r in ablation] == ["Q01", "Q02", "Q03", "Q22", "Q23", "Q24"],
            "ablation questions")
    variants = ["现版", "只改提示", "只换顺序"]
    for r in ablation:
        require(set(r["scores"]) == set(variants), "ablation variants")
        for vote in r["scores"].values():
            validate_vote(vote)
    totals = [sum(r["scores"][k]["score"] == 2 for r in ablation) for k in variants]
    require(totals == [4, 5, 6], "ablation totals")
    return stats, dict(zip(variants, totals))


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(headers), line(["---"]*len(headers)), *map(line, rows)])


def report(stats, names, ablation=None):
    parts = ["# 中文长对话双轨盲测",
             table(["策略", "事实满分 /24", "情绪满分 /24", "综合 /10"],
                   [(names[s], z["fact"], z["emotion"], f'{z["score"]:.4f}') for s, z in stats.items()]),
             "## 各维度满分数（事实 / 情绪，每项 3 题）",
             table(["维度", *names.values()],
                   [[d, *[f"{a} / {b}" for a, b in (z["matrix"][d] for z in stats.values())]]
                    for d in next(iter(stats.values()))["matrix"]]),
             "## 事实裁判偏置复核",
             table(["策略", "单出处", "全文", "满分数变化"],
                   [(names[s], z["source"], z["fact"], f'{z["fact"]-z["source"]:+d}')
                    for s, z in stats.items()])]
    if ablation:
        parts += ["## 证据可见性（各列独立计数）",
                  table(["策略", "库里有", "进入最终请求", "事实答对"],
                        [(names[s], z["stored"], z["requested"], z["fact"]) for s, z in stats.items()]),
                  "本地查原文，深整查背景与笔记，分层查卡片和索引，账本查索引。"
                  "请求排除题面。Q22 要求留空与等你相距不超过 45 字，其余按字面命中。",
                  "## 百轮成本估算（元，首整另计）",
                  table(["策略", "相邻前缀", "高峰热读", "高峰冷读", "空闲热读", "首整"],
                        [(names[s], f'{c["ratio"]:.1%}', f'{c["warmPeak"]:.4f}', f'{c["coldPeak"]:.4f}',
                          f'{c["warmOffPeak"]:.4f}', f'{c["init"]["peak"]:.4f}')
                         for s, c in ((s, z["cost"]) for s, z in stats.items())]),
                  "六题消融复判　" + "，".join(f"{k} {v}/6" for k, v in ablation.items()),
                  "离线校验通过"]
    return "\n\n".join(parts)
