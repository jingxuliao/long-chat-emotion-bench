import re

from .loader import nonempty


def verify_quote(history, quote, ref=None, *, turn=None, speaker=None):
    """Offsets count Unicode characters from the start of this speaker's utterance."""
    if ref is not None:
        if turn is not None or speaker is not None or not isinstance(ref, str):
            return False
        match = re.fullmatch(r"\[([1-9][0-9]{0,2})([UA])@([0-9]{1,9})\]", ref)
        if not match:
            return False
        turn, speaker, offset = int(match[1]), match[2], int(match[3])
    if type(turn) is not int or not 1 <= turn <= len(history) or not nonempty(quote):
        return False
    if speaker not in ("U", "A", "程葵", "许砚"):
        return False
    text = history[turn-1][int(speaker in ("A", "许砚"))]
    return quote in text if ref is None else text.startswith(quote, offset)
