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

def _is_real(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float('inf')

def fit_linear_rule(pairs, max_iter=3, z_cut=3.0):
    pairs = [(float(x), float(y)) for x, y in pairs]
    if len(pairs) < 3:
        return None
    for _ in range(max_iter):
        n = len(pairs)
        if n < 3:
            return None
        mean_x = sum(x for x, _ in pairs) / n
        mean_y = sum(y for _, y in pairs) / n
        denom = sum((x - mean_x) ** 2 for x, _ in pairs)
        if denom == 0:
            return None
        a = sum((x - mean_x) * (y - mean_y) for x, y in pairs) / denom
        b = mean_y - a * mean_x
        resid = [y - (a * x + b) for x, y in pairs]
        ss_res = sum(r * r for r in resid)
        rmse = (ss_res / n) ** 0.5
        if rmse == 0:
            break
        kept = [(p, r) for p, r in zip(pairs, resid) if abs(r) / rmse <= z_cut]
        if len(kept) == len(pairs):
            break
        pairs = [p for p, _ in kept]
    n = len(pairs)
    if n < 3:
        return None
    mean_y = sum(y for _, y in pairs) / n
    ss_tot = sum((y - mean_y) ** 2 for _, y in pairs)
    ss_res = sum((y - (a * x + b)) ** 2 for x, y in pairs)
    r2 = (1.0 if ss_res == 0 else 0.0) if ss_tot == 0 else 1 - ss_res / ss_tot
    xs = [x for x, _ in pairs]
    return {'a': a, 'b': b, 'r2': r2, 'n': n, 'rmse': (ss_res / n) ** 0.5, 'x_min': min(xs), 'x_max': max(xs)}

def build_index(examples):
    index = defaultdict(list)
    numeric_pairs = []
    for ex in examples:
        e = _to_example(ex)
        index[detect_type(e.input)].append(e)
        if _is_real(e.input) and _is_real(e.answer):
            numeric_pairs.append((e.input, e.answer))
    index['_rule'] = fit_linear_rule(numeric_pairs)
    return index

def guess_answer(index):
    counts = Counter()
    originals = {}
    for key_kind, lst in index.items():
        if key_kind.startswith('_'):
            continue
        for e in lst:
            key = _answer_key(e.answer)
            counts[key] += 1
            originals.setdefault(key, e.answer)
    if not counts:
        return None
    key, _ = counts.most_common(1)[0]
    return originals[key]

THRESHOLDS = {'text': 0.6, 'number': 0.8, 'bool': 1.0, 'sequence': 0.6, 'dict': 0.6, 'none': 1.0}

def generalize_with_evidence(index, new_case, k=5, threshold=None, min_vote=0.5):
    kind = detect_type(new_case)
    if threshold is None:
        threshold = THRESHOLDS.get(kind, 0.8)
    def fallback(top):
        return {'answer': guess_answer(index), 'confidence': 0.0, 'fallback_used': True, 'top': top, 'method': 'fallback'}
    candidates = index.get(kind, [])
    if not candidates:
        return fallback([])
    scored = [(similarity(kind, ex.input, new_case), idx, ex) for idx, ex in enumerate(candidates)]
    scored.sort(key=lambda t: (-t[0], t[1]))
    top_pairs = scored[:k]
    top = [(s, ex.answer) for s, _, ex in top_pairs]
    exact = [ex for s, _, ex in top_pairs if s >= 1.0]
    if exact:
        counts = Counter(_answer_key(ex.answer) for ex in exact)
        best_key, cnt = counts.most_common(1)[0]
        best = next(ex.answer for ex in exact if _answer_key(ex.answer) == best_key)
        return {'answer': best, 'confidence': cnt / len(exact), 'fallback_used': False, 'top': top, 'method': 'knn'}
    votes = defaultdict(float)
    originals = {}
    for score, _, ex in top_pairs:
        if score >= threshold:
            key = _answer_key(ex.answer)
            votes[key] += score
            originals.setdefault(key, ex.answer)
    total = sum(votes.values())
    if total == 0:
        return fallback(top)
    best_key = max(votes, key=lambda key: votes[key])
    conf = votes[best_key] / total
    if conf >= min_vote:
        return {'answer': originals[best_key], 'confidence': conf, 'fallback_used': False, 'top': top, 'method': 'knn'}
    return {**fallback(top), 'confidence': conf}

def generalize_with_rule(index, new_case, k=5, threshold=None, min_vote=0.5, min_r2=0.95):
    kind = detect_type(new_case)
    rule = index.get('_rule')
    if kind == 'number' and rule and rule['r2'] >= min_r2 and _is_real(new_case):
        x = float(new_case)
        pred = rule['a'] * x + rule['b']
        out_of_range = not (rule['x_min'] <= x <= rule['x_max'])
        if abs(pred - round(pred)) < 1e-6:
            pred = int(round(pred))
        return {'answer': pred, 'confidence': rule['r2'], 'fallback_used': False, 'top': [], 'method': 'rule_linear', 'out_of_range': out_of_range, 'rule': rule}
    res = generalize_with_evidence(index, new_case, k=k, threshold=threshold, min_vote=min_vote)
    res.setdefault('out_of_range', False)
    return res

def generalize(index, new_case, k=5, threshold=None, min_vote=0.5):
    return generalize_with_evidence(index, new_case, k=k, threshold=threshold, min_vote=min_vote)['answer']