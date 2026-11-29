from __future__ import annotations
from collections import defaultdict, Counter
from difflib import SequenceMatcher
import re
from dataclasses import dataclass
from typing import Any

ARABIC_DIACRITICS = re.compile(r'[\u064B-\u0652\u0640]')
ALEF_MAP = str.maketrans({'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ة': 'ه', 'ى': 'ي', 'ؤ': 'و', 'ئ': 'ي'})
PUNCT = re.compile(r'[^\w\s]')

@dataclass
class Example:
    input: Any
    answer: Any

def detect_type(value):
    if isinstance(value, bool):
        return 'bool'
    if isinstance(value, (int, float)):
        return 'number'
    if isinstance(value, str):
        return 'text'
    if isinstance(value, dict):
        return 'dict'
    if isinstance(value, (list, tuple)):
        return 'sequence'
    if value is None:
        return 'none'
    return 'other'

def normalize_text(s):
    s = ARABIC_DIACRITICS.sub('', str(s))
    s = s.translate(ALEF_MAP)
    s = PUNCT.sub(' ', s)
    return ' '.join(s.split()).lower()

def sim_bool(a, b):
    return 1.0 if a == b else 0.0

def sim_number(a, b):
    if a == b:
        return 1.0
    denom = max(abs(a), abs(b))
    if denom == 0:
        return 0.0
    return max(0.0, 1 - abs(a - b) / denom)

def sim_text(a, b):
    a_n, b_n = normalize_text(a), normalize_text(b)
    if a_n == b_n:
        return 1.0
    if not a_n or not b_n:
        return 0.0
    char_sim = SequenceMatcher(None, a_n, b_n, autojunk=False).ratio()
    set_a, set_b = set(a_n.split()), set(b_n.split())
    jaccard = len(set_a & set_b) / len(set_a | set_b)
    sim = 0.5 * char_sim + 0.5 * jaccard
    short = min(len(a_n), len(b_n))
    if short < 4:
        sim *= short / 4
    return sim

def sim_sequence(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    try:
        return SequenceMatcher(None, list(a), list(b), autojunk=False).ratio()
    except TypeError:
        ra = [repr(x) for x in a]
        rb = [repr(x) for x in b]
        return SequenceMatcher(None, ra, rb, autojunk=False).ratio()

def sim_dict(a, b):
    if not a and not b:
        return 1.0
    keys = set(a) | set(b)
    if not keys:
        return 1.0
    total = 0.0
    for k in keys:
        if k in a and k in b:
            total += similarity(detect_type(a[k]), a[k], b[k])
    return total / len(keys)

SIMILARITY = {
    'bool': sim_bool,
    'number': sim_number,
    'text': sim_text,
    'sequence': sim_sequence,
    'dict': sim_dict,
    'none': lambda a, b: 1.0 if a is None and b is None else 0.0,
}

def similarity(kind, a, b):
    fn = SIMILARITY.get(kind)
    if fn is None:
        return 1.0 if a == b else 0.0
    return fn(a, b)

def _to_example(ex):
    if isinstance(ex, Example):
        return ex
    if isinstance(ex, dict) and 'input' in ex:
        return Example(ex['input'], ex.get('answer'))
    if hasattr(ex, 'input'):
        return Example(ex.input, getattr(ex, 'answer', None))
    return Example(ex, None)

def _answer_key(answer):
    try:
        hash(answer)
        return answer
    except TypeError:
        return repr(answer)

def _is_real