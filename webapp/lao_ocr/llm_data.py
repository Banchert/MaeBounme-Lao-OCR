"""Training data for the constrained Lao OCR word-corrector LLM (Gemma 4 E2B LoRA, later distilled).

Every example: a Lao sentence as the OCR read it, with up to 3 unsure words replaced by [n] slots, each slot
with a candidate list (first = what the OCR read). The model must answer `n=<candidate>` or `n=keep` - nothing
else. Application code rejects any answer outside the list, so the model can never invent text.

Stage 1 (now, CPU only): OCR errors are SIMULATED from the confusion pairs the app already repairs
(ocr_engine.js repairLaoToken) + dropped / swapped tone marks and vowels.
Stage 2 (after r20): errors + candidates come from the real r20 recognizer reading rendered pages
(see TODO in `real_ocr_examples`), which replaces most of the simulated share.

  .venv-lao\\Scripts\\python.exe -m lao_ocr.llm_data --n 200 --out datasets/lao-llm/sample200.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TXT = ROOT / 'datasets' / 'lao-text'
LEX = next((p for p in (ROOT / 'lao-ocr-chrome-extension' / 'models' / 'lao_lexicon.json',
                         ROOT.parent / 'models' / 'lao_lexicon.json',                  # GitHub release layout
                         ROOT.parent / 'chrome-extension' / 'models' / 'lao_lexicon.json') if p.is_file()),
           ROOT / 'lao-ocr-chrome-extension' / 'models' / 'lao_lexicon.json')

# Ground truth = the filtered corpus of lao_ocr/clean_corpus.py (typo / broken-font / OCR'd pages removed).
CLEAN = ROOT / 'datasets' / 'lao-llm' / 'clean'
CLEAN_SOURCES = {'dom.txt': 4, 'sites.txt': 3, 'news.txt': 2, 'voa.txt': 2, 'web.txt': 2, 'hplt2.txt': 1, 'glotcc.txt': 1,
                 'madlad.txt': 1, 'seapile.txt': 1, 'wiki.txt': 1, 'books.txt': 1, 'bench.txt': 1, 'addresses.txt': 1}
# fallback while clean/ is not built yet: raw human-typed files (hf_extra/noisy_laws_ocr.txt is OCR output, never used)
SOURCES = {
    'dom_admin_law.txt': 3, 'dom_economy.txt': 2, 'dom_meeting.txt': 2, 'dom_speech.txt': 1, 'dom_education.txt': 1,
    'dom_health.txt': 1, 'dom_agriculture.txt': 1, 'dom_tech_science.txt': 1, 'dom_culture_religion.txt': 1,
    'dom_places.txt': 1, 'dom_story.txt': 1, 'dom_colloquial.txt': 1, 'dom_lessons.txt': 1,
    'ext/ext_voa_lao.txt': 2, 'ext/ext_news.txt': 2, 'hf_extra/ext_laonews2.txt': 2, 'hf_extra/ext_laobench.txt': 1,
    'addresses.txt': 1,
}
SYSTEM = ('ເຈົ້າແມ່ນຕົວກວດຄຳຜິດຂອງ OCR ພາສາລາວ. ສຳລັບແຕ່ລະ [n] ເລືອກຄຳທີ່ຖືກຕ້ອງຈາກລາຍການເທົ່ານັ້ນ, '
          'ຕອບ n=ຄຳ ຫຼື n=keep ຖ້າຄຳທີ່ OCR ອ່ານຖືກແລ້ວ ຫຼື ບໍ່ແນ່ໃຈ (ຊື່ຄົນ, ຊື່ບໍລິສັດ). ຫ້າມຕອບຢ່າງອື່ນ.')

CONF = {
    'ຂ': 'ຊ', 'ຊ': 'ຂ', 'ບ': 'ປ', 'ປ': 'ບ', 'ຜ': 'ຝ', 'ຝ': 'ຜ', 'ພ': 'ຟ', 'ຟ': 'ພ', 'ຄ': 'ດ', 'ດ': 'ຄຕ', 'ຕ': 'ດ',
    'ທ': 'ຫ', 'ຫ': 'ທ', 'ນ': 'ມ', 'ມ': 'ນ', 'ງ': 'າ', 'າ': 'ງ', 'ໂ': 'ໃໄ', 'ໃ': 'ໄໂ', 'ໄ': 'ໃໂ', 'ຍ': 'ຢ', 'ຢ': 'ຍ',
    'ໝ': 'ຫ', 'ໜ': 'ຫ', 'ອ': 'ວ', 'ວ': 'ອ',
}
MARKCONF = {'່': '້', '້': '່', 'ຸ': 'ູ', 'ູ': 'ຸ', 'ິ': 'ີ', 'ີ': 'ິ', 'ຶ': 'ື', 'ື': 'ຶ', 'ັ': 'ົ', 'ົ': 'ັ'}
DROPPABLE = set('ຸູ່້ິີຶືັົໍ໌')
DEPENDENT = set('ັິີຶືຸູົຼ່້໊໋໌ໍະາຳ')  # cannot start a word: a slot starting / followed by one splits a syllable
TOP = 25000  # only reasonably common lexicon words become slots (rare lexicon entries hold typos)
LAO_RUN = re.compile(r'[຀-ໟ]+')
# mixture of example kinds (stage 1)
MIX = [('keep', .45), ('mark', .20), ('cons', .10), ('name', .12), ('multi', .08), ('drop', .05)]


def norm(s: str) -> str:
    return s.replace('​', '').replace('ໍາ', 'ຳ').replace('\xa0', ' ')


class Lex:
    def __init__(self):
        w = json.loads(LEX.read_text(encoding='utf-8'))['w']
        self.rank = {norm(x): i for i, x in enumerate(w)}
        self.maxlen = max(map(len, self.rank))

    def __contains__(self, w):
        return w in self.rank

    def segment(self, run: str):
        """greedy longest match -> [(word, in_lexicon)]"""
        out, i, buf = [], 0, ''
        while i < len(run):
            for L in range(min(self.maxlen, len(run) - i), 1, -1):
                if run[i:i + L] in self.rank:
                    if buf:
                        out.append((buf, False)); buf = ''
                    out.append((run[i:i + L], True)); i += L
                    break
            else:
                buf += run[i]; i += 1
        if buf:
            out.append((buf, False))
        return out


def corruptions(w: str, kind: str, rng: random.Random) -> list[str]:
    """plausible OCR misreadings of w"""
    out = set()
    for i, c in enumerate(w):
        if kind in ('mark', 'any') and c in MARKCONF:
            out.add(w[:i] + MARKCONF[c] + w[i + 1:])
        if kind in ('cons', 'any') and c in CONF:
            for a in CONF[c]:
                out.add(w[:i] + a + w[i + 1:])
        if kind in ('drop', 'mark', 'any') and c in DROPPABLE:
            out.add(w[:i] + w[i + 1:])
    out.discard(w)
    return list(out)


class Gen:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.lex = Lex()
        self.files = [(CLEAN / f, wt) for f, wt in CLEAN_SOURCES.items() if (CLEAN / f).exists() and (CLEAN / f).stat().st_size > 100000]
        if not (CLEAN / 'report.json').exists() or not self.files:
            self.files = [(TXT / f, wt) for f, wt in SOURCES.items() if (TXT / f).exists()]
        self.offsets = {}

    def sentence(self) -> str:
        """random line from a weighted source via random seek (files are big)"""
        f = self.rng.choices([p for p, _ in self.files], [w for _, w in self.files])[0]
        size = f.stat().st_size
        with open(f, 'rb') as fh:
            for _ in range(20):
                fh.seek(self.rng.randrange(max(1, size - 2000)))
                fh.readline()
                ln = norm(fh.readline().decode('utf-8', 'ignore')).strip()
                if 15 <= len(ln) <= 160 and len(LAO_RUN.findall(ln)) and sum(len(r) for r in LAO_RUN.findall(ln)) > .6 * len(ln.replace(' ', '')):
                    return ln
        return ''

    def tokens(self, line):
        """[(text, is_lao_word, in_lexicon)] keeping all non-Lao text verbatim"""
        toks, pos = [], 0
        for m in LAO_RUN.finditer(line):
            if m.start() > pos:
                toks.append((line[pos:m.start()], False, False))
            run = m.group()
            seg = self.lex.segment(run)
            if 3 <= len(run) <= 10 and len(seg) > 1 and run not in self.lex:
                toks.append((run, True, False))      # short space-separated non-lexicon word: name / rare term, one unit
            else:
                toks += [(w, True, inl) for w, inl in seg]
            pos = m.end()
        if pos < len(line):
            toks.append((line[pos:], False, False))
        return toks

    def distractors(self, w: str, k: int) -> list[str]:
        """candidates the lexicon would offer: real words one edit away (as the app's repair does)"""
        c = [x for x in corruptions(w, 'any', self.rng) if x in self.lex]
        c.sort(key=lambda x: self.lex.rank[x])
        return c[:k]

    def example(self):
        rng = self.rng
        kind = rng.choices([k for k, _ in MIX], [p for _, p in MIX])[0]
        for _ in range(8 if kind == 'name' else 1):      # names are rarer in text: look a bit harder
            ex = self._example(kind)
            if ex:
                return ex
        return None

    def _example(self, kind):
        rng = self.rng
        line = self.sentence()
        if not line:
            return None
        toks = self.tokens(line)
        def whole(i):      # token is a whole-syllable unit (no mark split off to / from a neighbour)
            t = toks[i][0]
            nxt = toks[i + 1][0] if i + 1 < len(toks) else ' '
            return t[0] not in DEPENDENT and nxt[0] not in DEPENDENT
        words = [i for i, (t, lao, inl) in enumerate(toks)
                 if lao and inl and len(t) >= 2 and self.lex.rank[t] < TOP and whole(i)]
        oov = [i for i, (t, lao, inl) in enumerate(toks) if lao and not inl and len(t) >= 3 and whole(i)]
        n_slots = rng.choice([2, 3]) if kind == 'multi' else 1
        slots = []                                            # (tok index, ocr_reading, truth, candidates)
        pool = words[:]
        rng.shuffle(pool)
        if kind == 'name':
            if not oov:
                return None
            i = rng.choice(oov); t = toks[i][0]
            near = [x for x in corruptions(t, 'any', rng) if x in self.lex]   # tempting lexicon "fixes"
            if not near:
                near = self.distractors(t, 2) or [x for x in corruptions(t, 'any', rng)][:2]
            if not near:
                return None
            slots.append((i, t, t, [t] + near[:3]))
        else:
            for i in pool:
                if len(slots) >= n_slots:
                    break
                t = toks[i][0]
                sub = kind if kind in ('mark', 'cons', 'drop') else rng.choice(['mark', 'cons', 'drop', 'keep', 'keep'])
                if kind == 'keep' or sub == 'keep':
                    alts = self.distractors(t, 3) or [x for x in corruptions(t, 'any', rng)][:2]
                    if alts:
                        slots.append((i, t, t, [t] + alts))
                    continue
                bad = corruptions(t, sub, rng)
                if not bad:
                    continue
                r = rng.choice(bad)
                if r in self.lex and self.lex.rank[r] < self.lex.rank[t]:
                    continue                                      # a more common real word: context-only case, skip in stage 1
                others = [x for x in self.distractors(t, 3) if x != r]
                cands = [r, t] + others[:2]
                cands = [cands[0]] + rng.sample(cands[1:], len(cands) - 1)
                slots.append((i, r, t, cands))
        if not slots:
            return None
        slots.sort()
        text, n, ans, lists = [], 0, [], []
        sl = {s[0]: s for s in slots}
        for i, (t, _, _) in enumerate(toks):
            if i in sl:
                n += 1
                _, r, truth, cands = sl[i]
                text.append(f'[{n}]')
                lists.append(f'[{n}] ' + ' | '.join(dict.fromkeys(cands)))
                ans.append(f'{n}=keep' if r == truth else f'{n}={truth}')
            else:
                text.append(t)
        user = 'ຂໍ້ຄວາມ: ' + ''.join(text) + '\n' + '\n'.join(lists)
        return {'kind': kind, 'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user},
                                           {'role': 'assistant', 'content': ' '.join(ans)}]}


def real_ocr_examples():
    """TODO stage 2 (after r20 + detector training): render clean lines with DocPageStream / all 343 fonts,
    read with the r20 recognizer (width TTA), align OCR words to truth, take top-k CTC beam words as candidates."""
    raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--out', default='datasets/lao-llm/sample200.jsonl')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    g = Gen(a.seed)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    cnt, kinds = 0, {}
    with open(out, 'w', encoding='utf-8') as f:
        while cnt < a.n:
            ex = g.example()
            if ex:
                f.write(json.dumps(ex, ensure_ascii=False) + '\n')
                cnt += 1; kinds[ex['kind']] = kinds.get(ex['kind'], 0) + 1
    print(out, cnt, kinds)


if __name__ == '__main__':
    main()
