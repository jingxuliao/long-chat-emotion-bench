from random import Random


def blind(answers, question_id, seed="whale"):
    """Map stable strategy identifiers to a reproducible anonymous ballot."""
    if not 1 <= len(answers) <= 4:
        raise ValueError("expected 1–4 answers")
    keys = sorted(answers)
    Random(seed + question_id).shuffle(keys)
    mapping = dict(zip("ABCD", keys))
    return {label: answers[key] for label, key in mapping.items()}, mapping


def unblind(ballot, mapping):
    if set(ballot) != set(mapping) or len(set(mapping.values())) != len(mapping):
        raise ValueError("invalid ballot labels")
    return {key: ballot[label] for label, key in mapping.items()}
