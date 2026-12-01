"""Lao syllable-structure checker: finds marks (vowels / tones) in impossible positions and proposes fixes.

Rules follow the user's lao-font-craft ValidatedLaoSyllableGenerator (consonant clusters, lead / upper /
lower vowels, tones, finals) but in the standard Unicode typing order used by real Lao text:

    [lead vowel ເແໂໄໃ] initial [ຼ] [cluster ວ] [upper/lower vowel] [tone] [ າ ະ ຳ ຽ ] [final [ະ]] [໌]

e.g. ກິ່ນ (vowel, then tone; 99.8% of typed VOA text). Consonant sequences are always allowed (loan words,
abbreviations); the checker only judges where marks sit, which is what OCR gets wrong:

    ກ່ິນ (tone before upper vowel)   ກາ່ (tone after າ)   ່ກ (mark at word start)   ກັ / ກົ (no final)
    ກິ່່ (double tone)                ເ (lead vowel alone)  ກິາ (two vowels)            ກະ່ (mark after ະ)

API:
    valid(token)                -> bool        token = one run of Lao letters/marks (no spaces / digits)
    bad_spans(text)             -> [(start, end, token)] invalid tokens in a line
    prefix_ok(token)            -> bool        can this still become valid? (for beam-search pruning)
    repairs(token, lex=None)    -> [str]       valid strings 1 mark-edit away, best first
    check_line(text, lex=None)  -> [(start, end, token, [repairs])]

CLI:  python -m lao_ocr.lao_syllable test            built-in good / bad examples
      python -m lao_ocr.lao_syllable scan FILE [N]   share of invalid tokens + samples
"""
from __future__ import annotations

import collections
import sys

import regex
import unicodedata

C = 'ກຂຄງຈສຊຍດຕຖທນບປຜຝພຟມຢຣລວຫອຮໜໝ'
LEADS = 'ເແໂໄໃ'
UP = 'ັິີຶືົໍ'
LOW = 'ຸູ'
TONES = '່້໊໋'
POSTS = 'າະຳຽ'
MARKS = UP + LOW + TONES + 'ະາຳຽຼ໌'

_c, _t = f'[{C}]', f'[{TONES}]'
_core = (f'(?:ົ{_t}?າ'                      # ເCົາ
         f'|ັ{_t}?ຽ'                        # old spelling ເCັຽ (ເອເຊັຽ)
         f'|ັ{_t}?(?={_c})'                  # ັ needs a following consonant (final / ວ ຍ ອ)
         f'|ົ{_t}?(?={_c})'
         f'|[ິີຶືຸູໍ]{_t}?'
         f'|{_t}?(?:າະ?|ະ|ຳ|ຽ)'
         f'|{_t}?)')
SYL = f'[{LEADS}]?(?:ຫ[ງຍນມລວຣ]|{_c})ຼ?(?:ວ(?=[{TONES}າ]))?{_core}(?:[ອວຍ]ະ|{_c})?໌?'
TOKEN = regex.compile(f'(?:{SYL})+')
RUN = regex.compile(f'[{C}{LEADS}{MARKS}]+')


_OLD_AM = regex.compile(f'ໍ([{TONES}]?)າ')


def norm(s: str) -> str:
    """Typing variants that look identical: NFC (tone after ຸ ູ), ໍ+tone+າ / ໍາ -> tone+ຳ, zero-width chars."""
    s = s.replace('​', '').replace('‌', '').replace('‍', '')
    return _OLD_AM.sub(lambda m: m.group(1) + 'ຳ', unicodedata.normalize('NFC', s))


def valid(token: str) -> bool:
    return TOKEN.fullmatch(norm(token)) is not None


def prefix_ok(token: str) -> bool:
    """False when no continuation can make the token valid (e.g. it already has ກ່ິ)."""
    return TOKEN.fullmatch(norm(token), partial=True) is not None


def bad_spans(text: str):
    return [(m.start(), m.end(), m.group()) for m in RUN.finditer(text) if not valid(m.group())]


def _edits(tok: str):
    """(string, cost) one mark-edit away. cost: swap neighbours 1 < move 2 < change tone 2 < delete 3."""
    n = len(tok)
    if 'ເເ' in tok:
        yield tok.replace('ເເ', 'ແ'), 0.5                    # ແ typed / read as two ເ
    for i, ch in enumerate(tok):
        if ch not in MARKS and ch not in LEADS:
            continue
        rest = tok[:i] + tok[i + 1:]
        yield rest, 3                                        # delete
        for j in range(max(0, i - 3), min(n, i + 4)):        # move
            if j != i:
                yield rest[:j] + ch + rest[j:], 1 if abs(j - i) == 1 else 2
        if ch in TONES:
            for t in TONES:
                if t != ch:
                    yield tok[:i] + t + tok[i + 1:], 2.5


def _candidates(token: str) -> dict:
    tok = norm(token)
    best = {}
    for e, cost in _edits(tok):
        if e and e != tok and valid(e) and cost < best.get(e, 9):
            best[e] = cost
    if any(c < 3 for c in best.values()):          # a mark can be moved: never delete one instead (ນຳ້ -> ນ້ຳ, not ນຳ)
        best = {e: c for e, c in best.items() if c < 3}
    return best


def repairs(token: str, lex=None, limit=5) -> list[str]:
    """Valid strings close to an invalid token, best first (lexicon coverage if lex given, then edit cost)."""
    best = _candidates(token)
    out = list(best)
    if lex is not None and hasattr(lex, 'segment'):
        cov = {e: sum(len(w) for w, ok in lex.segment(e) if ok) / len(e) for e in out}
        out.sort(key=lambda e: (-round(cov[e], 3), best[e]))
    else:
        out.sort(key=lambda e: best[e])
    return out[:limit]


def check_line(text: str, lex=None):
    return [(a, b, t, repairs(t, lex)) for a, b, t in bad_spans(text)]


def _cov(s, lex):
    if lex is None or not s:
        return 0.0
    return sum(len(w) for w, ok in lex.segment(s) if ok) / len(s)


_LM = []


def _charlm():
    if not _LM:
        try:
            from lao_ocr.lm_decode import CharLM
            _LM.append(CharLM())
        except Exception:   # noqa: BLE001
            _LM.append(None)
    return _LM[0]


def _lm_score(s, lm):
    return sum(lm.score(s[:i], ch) for i, ch in enumerate(s))


def line_bad_spans(text: str):
    """bad_spans, minus tokens cut by the image edge: a last token that is still a valid prefix (ເກຼັ|)
    and a first token that starts with a mark (|ັນ)."""
    out = []
    for a, b, t in bad_spans(text):
        if not text[b:].strip() and prefix_ok(t):
            continue
        if not text[:a].strip() and t[0] in MARKS:
            continue
        out.append((a, b, t))
    return out


_BAD_FORMS = []


def _bad_forms():
    """Known misspellings of common words (ກົດຫາຍ, ເຈົາແຂວງ ...), built by clean_corpus.build_bad_forms."""
    if not _BAD_FORMS:
        import json
        from pathlib import Path
        f = Path(__file__).resolve().parents[1] / 'datasets' / 'lao-llm' / 'clean' / 'bad_forms.json'
        try:
            bad = {norm(b) for b in json.loads(f.read_text(encoding='utf-8'))}
        except Exception:   # noqa: BLE001
            bad = set()
        lens = {len(b) for b in bad}
        _BAD_FORMS.append((bad, sorted(lens | {n + 1 for n in lens})))   # raw text may spell ຳ as ໍາ
    return _BAD_FORMS[0]


_LEXMAP = {}


def _lexmap(lex):
    """{normalised word: rank} (the app lexicon still has old spellings such as ນໍ້າ)."""
    if lex is None:
        return {}
    m = _LEXMAP.get(id(lex))
    if m is None:
        m = {}
        for w, r in getattr(lex, 'rank', {}).items():
            k = norm(w)
            if k not in m or r < m[k]:
                m[k] = r
        _LEXMAP.clear()
        _LEXMAP[id(lex)] = m
    return m


def _typo_fixes(w, lex):
    """lexicon words one mark edit away from a known misspelling (add / change a tone, ຫ -> ໝ ໜ ...)."""
    if lex is None:
        return []
    rank = _lexmap(lex)
    w = norm(w)
    cands = set()
    for i in range(1, len(w) + 1):
        for t in TONES + 'ັິີຶືຸູົໍ':
            cands.add(w[:i] + t + w[i:])
    for i, c in enumerate(w):
        for r in {'ຫ': 'ໝໜ', '່': '້', '້': '່', 'ິ': 'ີ', 'ີ': 'ິ', 'ຸ': 'ູ', 'ູ': 'ຸ'}.get(c, ''):
            cands.add(w[:i] + r + w[i + 1:])
        if c in MARKS:
            cands.add(w[:i] + w[i + 1:])
    return sorted((x for x in cands if x in rank), key=rank.get)[:3]


def _typos(tok, lex=None):
    """known misspellings inside a token; a form that is itself a dictionary word is never flagged."""
    bad, lens = _bad_forms()
    words = _lexmap(lex)
    n, out, i = len(tok), [], 0
    while i < n:
        hit = 0
        if tok[i] not in MARKS:
            for L in reversed(lens):
                if i + L <= n and (i + L == n or tok[i + L] not in MARKS):
                    k = norm(tok[i:i + L])
                    if k in bad and k not in words:
                        hit = L
                        break
        if hit:
            out.append((i, i + hit))
            i += hit
        else:
            i += 1
    return out


def suspect_spans(text: str, lex=None, unknown=True):
    """Words a person should look at, for highlighting in the app (nothing is changed):
        'bad'     marks in impossible places (ທາ່ນ, ກ່ິນ, ເເລະ)        + suggested fixes
        'typo'    a known misspelling of a common word (ກົດຫາຍ -> ກົດໝາຍ)
        'cut'     word cut at the line edge (ເກຼັ| at line end, |ັນ at line start)
        'unknown' piece of a Lao run not in the lexicon (lex needed; names also land here)
    Returns [(start, end, kind, [suggestions])] in text order (offsets into `text`)."""
    out = []
    pos = 0
    for line in text.split('\n'):
        for m in RUN.finditer(line):
            a, b, tok = m.start(), m.end(), m.group()
            if valid(tok):
                typo = _typos(tok, lex)
                for x, y in typo:
                    out.append((pos + a + x, pos + a + y, 'typo', _typo_fixes(tok[x:y], lex)))
                if unknown and lex is not None and not typo:
                    i = a
                    for w, ok in lex.segment(tok):
                        if not ok and len(w) >= 2 and any(c in C for c in w):
                            out.append((pos + i, pos + i + len(w), 'unknown', []))
                        i += len(w)
                continue
            at_end = not line[b:].strip()
            at_start = not line[:a].strip()
            if (at_end and prefix_ok(tok)) or (at_start and tok[0] in MARKS):
                out.append((pos + a, pos + b, 'cut', []))
            else:
                out.append((pos + a, pos + b, 'bad', repairs(tok, lex, limit=3)))
        pos += len(line) + 1
    return out


def _next_run(text, b):
    m = RUN.match(text, b + 1) if b < len(text) and text[b] == ' ' else None
    return m


def repair_line(text: str, lex=None, lm='auto') -> str:
    """Fix structurally impossible tokens in an OCR line: 1-mark edits, or re-join a mark split off by a
    stray space (ເຈົ້ າ -> ເຈົ້າ; only when one side starts with a mark). A change is kept only when it
    removes an impossible token; valid text and edge-cut words are never touched.
    Candidates are ranked by the Lao character n-gram LM (models/lao_charlm_*.npz) + edit cost."""
    if lm == 'auto':
        lm = _charlm()
    text = norm(text)
    skip = set()
    for _ in range(12):
        spans = [sp for sp in line_bad_spans(text) if sp[2] not in skip]
        if not spans:
            break
        a, b, tok = spans[0]
        opts = [(text[:a] + r + text[b:], cost) for r, cost in _candidates(tok).items()]
        if a >= 1 and text[a - 1] == ' ' and tok[0] in MARKS:
            opts.append((text[:a - 1] + text[a:], 0.5))            # ກ າ -> ກາ
        nxt = _next_run(text, b)
        if nxt and nxt.group()[0] in MARKS:
            opts.append((text[:b] + text[b + 1:], 0.5))            # ເຈົ້ າ -> ເຈົ້າ
        lo, hi = max(0, a - 12), b + 12
        base_bad = len(line_bad_spans(text[lo:hi])) if lo or hi < len(text) else len(spans)
        best, bscore = None, None
        for t2, cost in opts:
            win = t2[lo:hi + (len(t2) - len(text))]
            nbad = len(bad_spans(win))
            if nbad >= base_bad and nbad >= 1 and any(x[2] == tok for x in bad_spans(win)):
                continue                                           # did not remove this impossible token
            sc = 10 * nbad + 0.5 * cost
            if lm is not None:
                sc -= _lm_score(win, lm) / max(1, len(win)) * 8     # mean log10 prob per char
            else:
                sc -= 4 * _cov(win.replace(' ', ''), lex)
            if bscore is None or sc < bscore:
                best, bscore = t2, sc
        if best is None:
            skip.add(tok)                                          # cannot fix safely: leave it
            continue
        text = best
    return text


GOOD = ('ກິ່ນ ກ່ອນ ຄວາມ ກວ່າ ເມືອງ ເຮືອນ ຫຼາຍ ໜ້າ ໝາກ ເກາະ ແກະ ເຕັມ ກົນ ຫົວ ເມຍ ລ້ຽງ ຊ່ວຍ ເກີດ ເປີດ ເຂົ້າ '
        'ເອົາ ຄ່ຳ ນ້ຳ ກໍ່ ໄປ ໃຈ ລັອກ ສັນຍາ ປະເທດ ສາທາລະນະລັດ ປະຊາທິປະໄຕ ປະຊາຊົນ ລາວ ກຸ້ງ ຢູ່ ທີ່ ເຊື່ອ ເລື່ອງ '
        'ຂອງ ແລະ ເປັນ ໄດ້ ຈະ ນີ້ ເຊັ່ນ ວຽກງານ ຮຽນ ເຫັນ ເຈົ້າ ຫົວໜ້າ ຂ້າພະເຈົ້າ ເດືອນ ປີ ບໍ່ ຕໍ່ ສົ່ງ ພົບ ສຶກສາ ຊື່ '
        'ປຼາ ຂວາ ຄວນ ກວດ ເສັຍ ເມືອງ ສະບາຍດີ ຂອບໃຈ ອິນເຕີເນັດ ນໍ້າ ນໍາ ຂໍ່າ ເອເຊັຽ ເສັຽ ຍີ່ປຸ່ນ').split()
BAD = 'ກ່ິນ ກາ່ ່ກ ກັ ກົ ກິ່່ ເ ກິາ ກະ່ ກິີ ໄໄ ຸກ ກ້່ ເກົ ນາ້ ເເລະ ຕອນຄຳ່'.split()


def _lex():
    try:
        from lao_ocr.llm_data import Lex
        return Lex()
    except Exception:   # noqa: BLE001
        return None


def _test():
    lex = _lex()
    bad_good = [w for w in GOOD if not valid(w)]
    bad_bad = [w for w in BAD if valid(w)]
    print('good rejected:', bad_good or 'none')
    print('bad accepted :', bad_bad or 'none')
    for w in BAD:
        print(f'  {w:6} -> {" | ".join(repairs(w, lex)) or "-"}')
    return 1 if bad_good or bad_bad else 0


def _scan(path, n=200000, seed=0):
    tot = bad = 0
    lines_bad = 0
    ex = collections.Counter()
    lex = _lex()
    lines = []
    with open(path, encoding='utf-8', errors='ignore') as f:
        for i, ln in enumerate(f):
            if i >= n:
                break
            lines.append(ln.rstrip('\n'))
    for ln in lines:
        toks = RUN.findall(ln)
        bs = [t for t in toks if not valid(t)]
        tot += len(toks); bad += len(bs); lines_bad += bool(bs)
        ex.update(bs)
    print(f'{path}: {len(lines)} lines, {tot} tokens, invalid tokens {bad} ({100 * bad / max(1, tot):.3f}%), '
          f'lines with any {lines_bad} ({100 * lines_bad / max(1, len(lines)):.2f}%)')
    for w, c in ex.most_common(40):
        print(f'  {c:6}  {w}  -> {" | ".join(repairs(w, lex, limit=3))}')
    return 0


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'scan':
        sys.exit(_scan(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200000))
    sys.exit(_test())
