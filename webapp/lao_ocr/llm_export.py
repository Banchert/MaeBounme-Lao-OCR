"""Export the small Lao word checker (Gemma 3 270M KD student, runs/llm-gemma3-270m-kd/last) for the
Chrome extension and the mobile app (ONNX Runtime web / react-native).

  * vocabulary cut from 262k to the tokens Lao OCR prompts need (Lao, ASCII pieces, every token seen in
    training, byte fallback, chat tokens), closed under BPE merges so tokenizing stays exact for Lao text
  * a plain-PyTorch Gemma 3 forward with an explicit KV cache (one tensor for all layers), exported to ONNX
    and quantized to int8 -> models/lao_gemma_small/{model.onnx, tokenizer.json}
  * a pure-Python copy of the browser tokenizer + generator (same algorithm as the JS) to check parity

  .venv-lao\\Scripts\\python.exe -m lao_ocr.llm_export vocab
  .venv-lao\\Scripts\\python.exe -m lao_ocr.llm_export onnx
  .venv-lao\\Scripts\\python.exe -m lao_ocr.llm_export check
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'runs' / 'llm-gemma3-270m-kd' / 'last'
OUT = ROOT / 'models' / 'lao_gemma_small'
SPECIAL = ['<pad>', '<eos>', '<bos>', '<unk>', '<start_of_turn>', '<end_of_turn>']
GATE = 0.95                 # held-out: 24% of fixable errors fixed, 0.7% of correct words changed


def _is_lao(c):
    return 0x0E80 <= ord(c) <= 0x0EFF


# ---------------------------------------------------------------------------------------------- vocabulary
def build_vocab(a):
    t = json.loads((SRC / 'tokenizer.json').read_text(encoding='utf-8'))
    V = t['model']['vocab']
    merges = [tuple(m) if isinstance(m, list) else tuple(m.split(' ')) for m in t['model']['merges']]
    keep = set(SPECIAL) | {f'<0x{b:02X}>' for b in range(256)}
    for k in V:
        s = k.replace('▁', ' ')
        if all(_is_lao(c) or c == ' ' for c in s):
            keep.add(k)                                            # every Lao token
        elif all(0x20 <= ord(c) < 0x7F or c == '\n' or _is_lao(c) for c in s) and len(s) <= 2:
            keep.add(k)                                            # short ASCII / mixed pieces
    used = set()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SRC)
    for f in ('train', 'val'):
        for line in (ROOT / f'datasets/lao-llm/{f}.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            used.update(tok(tok.apply_chat_template(r['messages'], tokenize=False), add_special_tokens=False)['input_ids'])
    inv = {v: k for k, v in V.items()}
    keep |= {inv[i] for i in used if i in inv}
    keep |= {k for k in V if k in {'keep', '▁keep', 'user', 'model', '▁OCR', 'OCR'}}
    # close downward: every token's merge parents must exist too, else BPE can never build it
    parent = {}
    for a_, b_ in merges:
        parent.setdefault(a_ + b_, (a_, b_))
    stack = list(keep)
    while stack:
        k = stack.pop()
        if k in parent:
            for p in parent[k]:
                if p not in keep and p in V:
                    keep.add(p); stack.append(p)
    keep = {k for k in keep if k in V}
    old_ids = sorted(V[k] for k in keep)                          # new id = position in this list
    new_of = {o: n for n, o in enumerate(old_ids)}
    pieces = [inv[o] for o in old_ids]
    kept_merges = [[new_of[V[a_]], new_of[V[b_]], new_of[V[a_ + b_]]] for a_, b_ in merges
                   if a_ in keep and b_ in keep and (a_ + b_) in keep]
    OUT.mkdir(parents=True, exist_ok=True)
    spec = {s: new_of[V[s]] for s in SPECIAL}
    (OUT / 'tokenizer.json').write_text(json.dumps({
        'pieces': pieces, 'merges': kept_merges, 'special': spec,
        'bytes': [new_of[V[f'<0x{b:02X}>']] for b in range(256)],
        'system': __import__('lao_ocr.llm_data', fromlist=['SYSTEM']).SYSTEM, 'gate': GATE,
    }, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    np.save(OUT / 'old_ids.npy', np.array(old_ids, np.int64))
    print(f'kept {len(pieces)} of {len(V)} tokens, {len(kept_merges)} merges, used in data {len(used)}')


# ---------------------------------------------------------------------------------------------- tokenizer (= JS)
class SmallTok:
    def __init__(self, path=OUT / 'tokenizer.json'):
        d = json.loads(Path(path).read_text(encoding='utf-8'))
        self.pieces, self.special, self.bytes = d['pieces'], d['special'], d['bytes']
        self.system, self.gate = d['system'], d['gate']
        self.id = {p: i for i, p in enumerate(self.pieces)}
        self.rank = {(a, b): (r, c) for r, (a, b, c) in enumerate(d['merges'])}

    def encode(self, text):
        ids = []
        for ch in text.replace(' ', '▁'):
            if ch in self.id:
                ids.append(self.id[ch])
            else:
                ids += [self.bytes[b] for b in ch.encode('utf-8')]
        while len(ids) > 1:
            best, bi = None, -1
            for i in range(len(ids) - 1):
                r = self.rank.get((ids[i], ids[i + 1]))
                if r is not None and (best is None or r[0] < best[0]):
                    best, bi = r, i
            if best is None:
                break
            ids[bi:bi + 2] = [best[1]]
        return ids

    def decode(self, ids):
        out, buf = [], b''
        for i in ids:
            p = self.pieces[i]
            if re.fullmatch(r'<0x[0-9A-F]{2}>', p):
                buf += bytes([int(p[3:5], 16)]); continue
            if buf:
                out.append(buf.decode('utf-8', 'replace')); buf = b''
            if p in self.special:
                continue
            out.append(p.replace('▁', ' '))
        if buf:
            out.append(buf.decode('utf-8', 'replace'))
        return ''.join(out)

    def prompt(self, user):
        S = self.special
        return ([S['<bos>'], S['<start_of_turn>']] + self.encode('user\n' + self.system + '\n\n' + user.strip())
                + [S['<end_of_turn>']] + self.encode('\n') + [S['<start_of_turn>']] + self.encode('model\n'))


# ---------------------------------------------------------------------------------------------- model
def _torch_model(old_ids):
    import torch
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(SRC, dtype=torch.float32).eval()
    cfg = hf.config

    class Small(torch.nn.Module):
        """Gemma 3 text forward, batch 1, explicit cache k/v [layers, 1, kv_heads, past, head_dim]"""

        def __init__(self):
            super().__init__()
            self.m = hf.model
            self.emb = torch.nn.Parameter(hf.model.embed_tokens.weight.data[torch.as_tensor(old_ids)].clone())
            self.L, self.hd, self.nh, self.nkv = cfg.num_hidden_layers, cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
            self.types = cfg.layer_types
            rp = cfg.rope_parameters
            self.theta = {k: rp[k]['rope_theta'] for k in rp}
            self.scale = cfg.query_pre_attn_scalar ** -0.5
            self.eps = cfg.rms_norm_eps

        def norm(self, x, w):
            x32 = x.float()
            return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)) * (1.0 + w.float())

        def rope(self, x, pos, theta):
            half = self.hd // 2
            inv = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2 / self.hd))
            f = pos.float()[:, None] * inv[None]                    # [T, half]
            cos, sin = torch.cat([f.cos(), f.cos()], -1), torch.cat([f.sin(), f.sin()], -1)
            x1, x2 = x[..., :half], x[..., half:]
            return x * cos + torch.cat([-x2, x1], -1) * sin

        def forward(self, input_ids, past_k, past_v):
            T = input_ids.shape[1]
            P = past_k.shape[3]
            pos = torch.arange(T) + P
            h = self.emb[input_ids] * torch.tensor(cfg.hidden_size ** 0.5)
            kpos = torch.arange(P + T)
            mask = torch.where(kpos[None, :] <= pos[:, None], 0.0, -1e9)          # causal over cache + new
            nk, nv = [], []
            for i, layer in enumerate(self.m.layers):
                at = layer.self_attn
                x = self.norm(h, layer.input_layernorm.weight)
                q = at.q_proj(x).view(1, T, self.nh, self.hd).transpose(1, 2)
                k = at.k_proj(x).view(1, T, self.nkv, self.hd).transpose(1, 2)
                v = at.v_proj(x).view(1, T, self.nkv, self.hd).transpose(1, 2)
                q, k = self.norm(q, at.q_norm.weight), self.norm(k, at.k_norm.weight)
                th = self.theta[self.types[i]]
                q, k = self.rope(q, pos, th), self.rope(k, pos, th)
                k = torch.cat([past_k[i], k], 2); v = torch.cat([past_v[i], v], 2)
                nk.append(k); nv.append(v)
                kk = k.repeat_interleave(self.nh // self.nkv, 1); vv = v.repeat_interleave(self.nh // self.nkv, 1)
                s = (q @ kk.transpose(-1, -2)) * self.scale + mask
                o = (torch.softmax(s, -1) @ vv).transpose(1, 2).reshape(1, T, self.nh * self.hd)
                o = at.o_proj(o)
                h = h + self.norm(o, layer.post_attention_layernorm.weight)
                x = self.norm(h, layer.pre_feedforward_layernorm.weight)
                mlp = layer.mlp
                x = mlp.down_proj(torch.nn.functional.gelu(mlp.gate_proj(x), approximate='tanh') * mlp.up_proj(x))
                h = h + self.norm(x, layer.post_feedforward_layernorm.weight)
            h = self.norm(h[:, -1], self.m.norm.weight)
            logits = h @ self.emb.t()                                               # tied head, last token
            return logits, torch.stack(nk), torch.stack(nv)

    return Small().eval(), hf, cfg


def export_onnx(a):
    import torch
    old = np.load(OUT / 'old_ids.npy')
    model, hf, cfg = _torch_model(old)
    # parity with transformers on a real prompt
    st = SmallTok()
    row = json.loads((ROOT / 'datasets/lao-llm/val.jsonl').read_text(encoding='utf-8').splitlines()[0])
    ids = st.prompt(row['messages'][1]['content'])
    with torch.no_grad():
        ref = hf(input_ids=torch.as_tensor([old[ids]])).logits[0, -1][torch.as_tensor(old)]
        e = torch.zeros(cfg.num_hidden_layers, 1, cfg.num_key_value_heads, 0, cfg.head_dim)
        got, k, v = model(torch.as_tensor([ids]), e, e)
        got2, _, _ = model(torch.as_tensor([ids[-3:]]), *[x[:, :, :, :-3] for x in (k, v)])
    print('max |logit diff| full', float((ref - got[0]).abs().max()), ' cached', float((ref - got2[0]).abs().max()))
    f32 = OUT / 'model_f32.onnx'
    e1 = torch.zeros(cfg.num_hidden_layers, 1, cfg.num_key_value_heads, 4, cfg.head_dim)
    torch.onnx.export(model, (torch.as_tensor([ids[:5]]), e1, e1), str(f32), opset_version=17,
                      input_names=['input_ids', 'past_k', 'past_v'], output_names=['logits', 'present_k', 'present_v'],
                      dynamic_axes={'input_ids': {1: 'T'}, 'past_k': {3: 'P'}, 'past_v': {3: 'P'},
                                    'present_k': {3: 'PT'}, 'present_v': {3: 'PT'}}, dynamo=False)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(f32), str(OUT / 'model.onnx'), weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul', 'Gather'])
    for p in (f32, OUT / 'model.onnx'):
        print(p.name, f'{p.stat().st_size / 1e6:.1f} MB')


# ---------------------------------------------------------------------------------------------- generator (= JS)
def find_small() -> Path:
    """models/lao_gemma_small here, or in the GitHub release layout (webapp/../models)"""
    for d in (OUT, ROOT.parent / 'models' / 'lao_gemma_small', ROOT / 'lao-ocr-chrome-extension' / 'models' / 'lao_gemma_small',
              ROOT.parent / 'chrome-extension' / 'models' / 'lao_gemma_small'):
        if (d / 'model.onnx').is_file() or (d / 'model.onnx.0').is_file():
            return d
    raise FileNotFoundError('models/lao_gemma_small/model.onnx not found')


class SmallOnnx:
    def __init__(self, path=OUT / 'model.onnx', threads=4, tok=None):
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.log_severity_level = 3
        path = Path(path)
        # the apps / GitHub keep it as 2 parts (100 MB file limit): model.onnx.0 + model.onnx.1
        src = str(path) if path.is_file() else b''.join(Path(f'{path}.{i}').read_bytes() for i in (0, 1))
        self.sess = ort.InferenceSession(src, o, providers=['CPUExecutionProvider'])
        self.tok = tok or SmallTok(Path(path).parent / 'tokenizer.json')
        sh = self.sess.get_inputs()[1].shape
        self.L, self.nkv, self.hd = sh[0], sh[2], sh[4]

    def answer(self, user, max_new=40):
        """greedy answer text + per-token log-probs (same as lao_ocr.llm_correct._answer)"""
        ids = self.tok.prompt(user)
        k = v = np.zeros((self.L, 1, self.nkv, 0, self.hd), np.float32)
        out, lps, x = [], [], ids
        for _ in range(max_new):
            lg, k, v = self.sess.run(None, {'input_ids': np.array([x], np.int64), 'past_k': k, 'past_v': v})
            lg = lg[0].astype(np.float64)
            m = lg.max(); lse = m + math.log(np.exp(lg - m).sum())
            t = int(lg.argmax())
            if t in (self.tok.special['<eos>'], self.tok.special['<end_of_turn>'], self.tok.special['<pad>']):
                break
            out.append(t); lps.append(lg[t] - lse); x = [t]
        return out, lps


def check(a):
    """tokenizer parity vs transformers + gate table of the ONNX model on held-out rows"""
    from transformers import AutoTokenizer
    sys.path.insert(0, str(ROOT))
    from lao_ocr.llm_eval import table
    from lao_ocr.llm_lora import load_rows, parse_answer
    tok = AutoTokenizer.from_pretrained(SRC)
    st = SmallTok()
    old = np.load(OUT / 'old_ids.npy')
    rows = load_rows('datasets/lao-llm/val.jsonl', a.n, 1)
    bad = 0
    for r in rows:
        p = tok.apply_chat_template(r['messages'][:-1], tokenize=False, add_generation_prompt=True)
        ref = tok(p, add_special_tokens=False)['input_ids']
        got = old[st.prompt(r['messages'][1]['content'])].tolist()
        bad += ref != got
    print(f'tokenizer: {len(rows) - bad}/{len(rows)} prompts identical to transformers')
    sm = SmallOnnx(a.model)
    scored = []
    for i, r in enumerate(rows):
        ids, lps = sm.answer(r['messages'][1]['content'])
        text, spans = '', []
        for j in range(len(ids)):
            nxt = st.decode(ids[:j + 1]); spans.append((len(text), len(nxt), lps[j])); text = nxt
        conf = {}
        for m in re.finditer(r'(\d+)=(\S+(?: [^\s=]+)*?)(?=\s+\d+=|\s*$)', text):
            conf[int(m.group(1))] = math.exp(sum(l for s, e, l in spans if e > m.start() and s < m.end()))
        scored.append((r, parse_answer(text), conf))
        if i % 200 == 0:
            print(f'  {i}/{len(rows)}', flush=True)
    for g in (0.8, 0.9, 0.95, 0.98):
        s = table(scored, g)
        print(f' gate {g}: fixes {s["fixed"]}/{s["need"]} = {s["fixed"] / s["need"]:.3f}   harm {s["harm"]}/{s["safe"]} = {s["harm"] / max(1, s["safe"]):.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['vocab', 'onnx', 'check'])
    ap.add_argument('--n', type=int, default=600)
    ap.add_argument('--model', default=str(OUT / 'model.onnx'))
    a = ap.parse_args()
    {'vocab': build_vocab, 'onnx': export_onnx, 'check': check}[a.cmd](a)


if __name__ == '__main__':
    main()
