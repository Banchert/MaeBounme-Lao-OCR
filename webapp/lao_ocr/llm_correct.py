"""Word corrector used at OCR time (web app): the Gemma 4 E2B teacher + LoRA adapter (lao_ocr/llm_lora.py)
picks, for each unsure word of a line, one of the candidates the OCR itself offers (CTC n-best beams + real
lexicon words one edit away) or keeps the OCR word. It can never write a word that is not in the list, and
it changes a word only when the answer's probability is >= GATE (held-out data: 0.8 -> 46% of fixable errors
fixed, 0.9% of correct words changed; 0.9 -> 40% / 0.6%).

    from lao_ocr.llm_correct import Corrector
    fixed = Corrector().correct([[('ocr line', score), ('beam 2', s), ...], ...])   # list of n-best per line
"""
from __future__ import annotations

import difflib
import math
import os
import re
import unicodedata
from pathlib import Path

try:
    import torch
except ImportError:          # the small ONNX checker needs no PyTorch
    torch = None

from .llm_data import LAO_RUN, SYSTEM, Gen

ROOT = Path(__file__).resolve().parents[1]
# base model: this PC's copy, the GitHub release's models/ folder, else downloaded from Hugging Face (Apache-2.0)
BASE = next((p for p in (ROOT / 'models' / 'gemma-4-E2B-it', ROOT.parent / 'models' / 'gemma-4-E2B-it')
             if (p / 'config.json').is_file()), os.environ.get('LAO_GEMMA_BASE', 'google/gemma-4-E2B-it'))
ADAPTER = next((p for p in (ROOT / 'runs' / 'llm-gemma4-e2b-lora' / 'adapter',
                            ROOT.parent / 'models' / 'gemma-lao-corrector-lora')
                if (p / 'adapter_config.json').is_file()), ROOT / 'runs' / 'llm-gemma4-e2b-lora' / 'adapter')
_INVISIBLE = re.compile('[​‌‍⁠﻿­]')
_OLD_AM = re.compile('ໍ([່-໋])າ')


def normalize_label(text: str) -> str:
    """same canonical form as lao_ocr.synth.normalize_label (ນໍ້າ -> ນ້ຳ, ໍາ -> ຳ, NFC)"""
    text = _INVISIBLE.sub('', text)
    text = _OLD_AM.sub(r'\1ຳ', text).replace('ໍາ', 'ຳ')
    text = unicodedata.normalize('NFC', text)
    return re.sub(r'\s+', ' ', text).strip()

GATE = 0.9          # 0.8 on held-out data; on real lines 0.8 also let through name / spelling changes
MAX_SLOTS = 3
LETTER = re.compile('[ກ-ໞ]')
ANS = re.compile(r'(\d+)=(\S+(?: [^\s=]+)*?)(?=\s+\d+=|\s*$)')


def _bounds(text, gen):
    out, p = [], 0
    for t, lao, inl in gen.tokens(text):
        out.append((p, p + len(t), lao, inl))
        p += len(t)
    return out


def _expand(bounds, i1, i2):
    s = [b for b in bounds if b[0] < max(i2, i1 + 1) and b[1] > i1] or [b for b in bounds if b[0] <= i1 <= b[1]]
    return (min(b[0] for b in s), max(b[1] for b in s)) if s else (i1, i2)


def _span_map(a, b):
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()

    def at(i, end):
        for tag, i1, i2, j1, j2 in ops:
            if i1 <= i < i2 or (end and i1 < i <= i2) or (i1 == i2 == i):
                return j1 + (i - i1) if tag == 'equal' else (j2 if end else j1)
        return len(b) if i >= len(a) else 0
    return ops, at


class Corrector:
    def __init__(self, adapter=ADAPTER, gate=GATE, device=0):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.gate = gate
        self.gen = Gen(0)
        self.tok = AutoTokenizer.from_pretrained(BASE)
        self.tok.padding_side = 'left'
        m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={'': device}, attn_implementation='sdpa')
        self.model = PeftModel.from_pretrained(m, adapter).merge_and_unload().eval()

    # ------------------------------------------------------------------ which words to ask about
    def _real(self, w):
        runs = LAO_RUN.findall(w)
        return bool(runs) and all(inl for r in runs for _, inl in self.gen.lex.segment(r))

    def slots(self, beams: list[str]):
        """-> [(start, end, ocr_word, candidates)] on beams[0]"""
        ocr = beams[0]
        bounds = _bounds(ocr, self.gen)
        spans = []
        for alt in beams[1:3]:                                    # the recognizer itself hesitated here
            ops, _ = _span_map(ocr, alt)
            spans += [_expand(bounds, i1, i2) for tag, i1, i2, _, _ in ops if tag != 'equal']
        spans += [(s, e) for s, e, lao, inl in bounds if lao and not inl and e - s >= 2]   # not a lexicon word
        merged = []
        for s in sorted(set(spans)):
            if merged and s[0] < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], s[1]))
            else:
                merged.append(s)
        out = []
        for a, b in merged:
            ow = ocr[a:b]
            if not ow.strip() or ow.strip() != ow or len(ow) > 24 or not LETTER.search(ow):
                continue
            cands, seen = [ow], {normalize_label(ow)}
            for alt in beams[1:]:
                _, at = _span_map(ocr, alt)
                w = alt[at(a, False):at(b, True)].strip()
                if w and normalize_label(w) not in seen and len(w) <= 24 and self._real(w):
                    cands.append(w); seen.add(normalize_label(w))
            if ' ' not in ow:
                for w in self.gen.distractors(ow, 3):
                    if normalize_label(w) not in seen:      # ນໍ້າ vs ນ້ຳ is the same word: not a choice
                        cands.append(w); seen.add(normalize_label(w))
            if len(cands) > 1:
                out.append((a, b, ow, cands[:5]))
        return out

    # ------------------------------------------------------------------ ask the model
    @staticmethod
    def _user(ocr, slots):
        text, pos, lists = [], 0, []
        for n, (a, b, _, cands) in enumerate(slots, 1):
            text += [ocr[pos:a], f'[{n}]']; pos = b
            lists.append(f'[{n}] ' + ' | '.join(cands))
        text.append(ocr[pos:])
        return 'ຂໍ້ຄວາມ: ' + ''.join(text) + '\n' + '\n'.join(lists)

    def _prompts(self, ocr, slots):
        user = self._user(ocr, slots)
        return self.tok.apply_chat_template([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}],
                                            tokenize=False, add_generation_prompt=True)

    @(torch.no_grad() if torch else (lambda f: f))
    def _answer(self, prompts, bs=16):
        res = []
        for i in range(0, len(prompts), bs):
            enc = self.tok(prompts[i:i + bs], return_tensors='pt', padding=True, add_special_tokens=False).to(self.model.device)
            g = self.model.generate(**enc, max_new_tokens=40, do_sample=False, output_scores=True,
                                    return_dict_in_generate=True)
            seq = g.sequences[:, enc['input_ids'].shape[1]:]
            lp = torch.stack([torch.log_softmax(s.float(), -1) for s in g.scores], 1).gather(-1, seq.unsqueeze(-1)).squeeze(-1).cpu()
            for b in range(len(seq)):
                ids, text, spans = seq[b].tolist(), '', []
                for j, t in enumerate(ids):
                    if t in (self.tok.eos_token_id, self.tok.pad_token_id):
                        break
                    nxt = self.tok.decode(ids[:j + 1], skip_special_tokens=True)
                    spans.append((len(text), len(nxt), float(lp[b, j])))
                    text = nxt
                ans = {}
                for m in ANS.finditer(text):
                    p = math.exp(sum(l for s, e, l in spans if e > m.start() and s < m.end()))
                    ans[int(m.group(1))] = (m.group(2).strip(), p)
                res.append(ans)
        return res

    def correct(self, nbests: list[list], log=None) -> list[str]:
        """nbests: per line the beam list [(text, score)] or [text], best first -> corrected lines"""
        raw = [[x[0] if isinstance(x, tuple) else x for x in nb] for nb in nbests]
        lines = [[normalize_label(x) for x in nb] for nb in raw]     # ນໍ້າ -> ນ້ຳ: lexicon spelling before slots
        jobs = []                                                 # (line index, slots chunk)
        for li, beams in enumerate(lines):
            if not beams or not LETTER.search(beams[0]):
                continue
            sl = self.slots(beams)
            for k in range(0, len(sl), MAX_SLOTS):
                jobs.append((li, sl[k:k + MAX_SLOTS]))
        out = [b[0] if b else '' for b in raw]                   # untouched lines stay exactly as read
        if not jobs:
            return out
        answers = self._answer([self._prompts(lines[li][0], sl) for li, sl in jobs])
        edits = {}
        for (li, sl), ans in zip(jobs, answers):
            for n, (a, b, ow, cands) in enumerate(sl, 1):
                w, p = ans.get(n, ('keep', 1.0))
                if w != 'keep' and w in cands and w != ow and p >= self.gate:
                    edits.setdefault(li, []).append((a, b, w))
                    if log:
                        log(f'  {ow} -> {w} ({p:.2f})')
        for li, ed in edits.items():
            s = lines[li][0]
            for a, b, w in sorted(ed, reverse=True):
                s = s[:a] + w + s[b:]
            out[li] = s
        return out


class SmallCorrector(Corrector):
    """Same slots / gate, answered by the Gemma 3 270M student exported to ONNX (lao_ocr/llm_export.py):
    CPU only, 133 MB, identical to the Chrome extension and the mobile app (lao_gemma_small.js)."""

    def __init__(self, model_dir=None, gate=None, threads=4):
        from .llm_export import SmallOnnx, SmallTok, find_small
        d = Path(model_dir) if model_dir else find_small()
        self.gen = Gen(0)
        self.sm = SmallOnnx(d / 'model.onnx', threads=threads, tok=SmallTok(d / 'tokenizer.json'))
        self.gate = gate or self.sm.tok.gate

    def _prompts(self, ocr, slots):
        return self._user(ocr, slots)

    def _answer(self, prompts, bs=0):
        res = []
        for user in prompts:
            ids, lps = self.sm.answer(user)
            text, spans = '', []
            for j in range(len(ids)):
                nxt = self.sm.tok.decode(ids[:j + 1]); spans.append((len(text), len(nxt), lps[j])); text = nxt
            ans = {}
            for m in ANS.finditer(text):
                p = math.exp(sum(l for s, e, l in spans if e > m.start() and s < m.end()))
                ans[int(m.group(1))] = (m.group(2).strip(), p)
            res.append(ans)
        return res
