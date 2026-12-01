/**
 * Small Lao word checker (Gemma 3 270M student, distilled from the Gemma 4 E2B teacher) for the Chrome
 * extension and the mobile app. JS port of lao_ocr/llm_correct.py (slots / prompts / gate) and
 * lao_ocr/llm_export.py (trimmed tokenizer + KV-cache greedy decoding). Keep the files in sync.
 *
 * The model only CHOOSES: for each unsure word of a line it picks one of the candidates the OCR itself
 * offered (CTC n-best beams + real lexicon words one edit away) or keeps the OCR word, and a word is
 * changed only when the answer's probability is >= gate (0.95: 24-30% of fixable errors fixed, 0.7% of
 * correct words changed on held-out data).
 *
 *   const g = new LaoGemmaSmall(ort, session, tokenizerJson, lexiconWords);
 *   const fixed = await g.correct([[beam1, beam2, ...], ...]);   // n-best per line, best first
 */
(function (root) {
  "use strict";

  const INVISIBLE = /[​‌‍⁠﻿­]/g;
  const OLD_AM = /ໍ([່-໋])າ/g;
  const LAO_RUN = /[຀-ໟ]+/g;
  const LETTER = /[ກ-ໞ]/;
  const ANS = /(\d+)=(\S+(?: [^\s=]+)*?)(?=\s+\d+=|\s*$)/g;
  const MAX_SLOTS = 3;
  const CONF = {
    "ຂ": "ຊ", "ຊ": "ຂ", "ບ": "ປ", "ປ": "ບ", "ຜ": "ຝ", "ຝ": "ຜ", "ພ": "ຟ", "ຟ": "ພ", "ຄ": "ດ", "ດ": "ຄຕ", "ຕ": "ດ",
    "ທ": "ຫ", "ຫ": "ທ", "ນ": "ມ", "ມ": "ນ", "ງ": "າ", "າ": "ງ", "ໂ": "ໃໄ", "ໃ": "ໄໂ", "ໄ": "ໃໂ", "ຍ": "ຢ", "ຢ": "ຍ",
    "ໝ": "ຫ", "ໜ": "ຫ", "ອ": "ວ", "ວ": "ອ"
  };
  const MARKCONF = { "່": "້", "້": "່", "ຸ": "ູ", "ູ": "ຸ", "ິ": "ີ", "ີ": "ິ", "ຶ": "ື", "ື": "ຶ", "ັ": "ົ", "ົ": "ັ" };
  const DROPPABLE = new Set("ຸູ່້ິີຶືັົໍ໌");

  // Hermes (React Native) may lack TextEncoder / TextDecoder / normalize: small built-in fallbacks
  function utf8Encode(str) {
    if (typeof TextEncoder !== "undefined") return new TextEncoder().encode(str);
    const out = [];
    for (const ch of str) {
      let c = ch.codePointAt(0);
      if (c < 0x80) out.push(c);
      else if (c < 0x800) out.push(0xc0 | (c >> 6), 0x80 | (c & 63));
      else if (c < 0x10000) out.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
      else out.push(0xf0 | (c >> 18), 0x80 | ((c >> 12) & 63), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
    }
    return out;
  }
  function utf8Decode(bytes) {
    if (typeof TextDecoder !== "undefined") return new TextDecoder("utf-8").decode(new Uint8Array(bytes));
    let s = "";
    for (let i = 0; i < bytes.length;) {
      const b = bytes[i];
      const n = b < 0x80 ? 1 : b >= 0xf0 ? 4 : b >= 0xe0 ? 3 : b >= 0xc0 ? 2 : 0;
      if (!n || i + n > bytes.length) { s += "�"; i++; continue; }
      let c = n === 1 ? b : b & (0xff >> (n + 1));
      for (let k = 1; k < n; k++) c = (c << 6) | (bytes[i + k] & 63);
      s += String.fromCodePoint(c); i += n;
    }
    return s;
  }
  const nfc = (s) => (typeof s.normalize === "function" ? s.normalize("NFC") : s);

  function normalizeLabel(text) {
    text = text.replace(INVISIBLE, "").replace(OLD_AM, "$1ຳ").split("ໍາ").join("ຳ");
    return nfc(text).replace(/\s+/g, " ").trim();
  }

  function lexNorm(s) {
    return s.split("​").join("").split("ໍາ").join("ຳ").split(" ").join(" ");
  }

  // ------------------------------------------------------------------ difflib.SequenceMatcher (autojunk=False)
  function opcodes(a, b) {
    const b2j = new Map();
    for (let j = 0; j < b.length; j++) {
      const c = b[j];
      if (!b2j.has(c)) b2j.set(c, []);
      b2j.get(c).push(j);
    }
    const longest = (alo, ahi, blo, bhi) => {
      let besti = alo, bestj = blo, bestsize = 0;
      let j2len = new Map();
      for (let i = alo; i < ahi; i++) {
        const nj = new Map();
        const js = b2j.get(a[i]) || [];
        for (const j of js) {
          if (j < blo) continue;
          if (j >= bhi) break;
          const k = (j2len.get(j - 1) || 0) + 1;
          nj.set(j, k);
          if (k > bestsize) { besti = i - k + 1; bestj = j - k + 1; bestsize = k; }
        }
        j2len = nj;
      }
      while (besti > alo && bestj > blo && a[besti - 1] === b[bestj - 1]) { besti--; bestj--; bestsize++; }
      while (besti + bestsize < ahi && bestj + bestsize < bhi && a[besti + bestsize] === b[bestj + bestsize]) bestsize++;
      return [besti, bestj, bestsize];
    };
    const queue = [[0, a.length, 0, b.length]];
    const blocks = [];
    while (queue.length) {
      const [alo, ahi, blo, bhi] = queue.pop();
      const [i, j, k] = longest(alo, ahi, blo, bhi);
      if (k) {
        blocks.push([i, j, k]);
        if (alo < i && blo < j) queue.push([alo, i, blo, j]);
        if (i + k < ahi && j + k < bhi) queue.push([i + k, ahi, j + k, bhi]);
      }
    }
    blocks.sort((x, y) => x[0] - y[0] || x[1] - y[1] || x[2] - y[2]);
    let i1 = 0, j1 = 0, k1 = 0;
    const nb = [];
    for (const [i2, j2, k2] of blocks) {
      if (i1 + k1 === i2 && j1 + k1 === j2) k1 += k2;
      else { if (k1) nb.push([i1, j1, k1]); i1 = i2; j1 = j2; k1 = k2; }
    }
    if (k1) nb.push([i1, j1, k1]);
    nb.push([a.length, b.length, 0]);
    const ops = [];
    let i = 0, j = 0;
    for (const [ai, bj, size] of nb) {
      let tag = "";
      if (i < ai && j < bj) tag = "replace";
      else if (i < ai) tag = "delete";
      else if (j < bj) tag = "insert";
      if (tag) ops.push([tag, i, ai, j, bj]);
      i = ai + size; j = bj + size;
      if (size) ops.push(["equal", ai, i, bj, j]);
    }
    return ops;
  }

  function spanMap(a, b) {
    const ops = opcodes(a, b);
    const at = (i, end) => {
      for (const [tag, i1, i2, j1, j2] of ops) {
        if ((i1 <= i && i < i2) || (end && i1 < i && i <= i2) || (i1 === i2 && i2 === i)) {
          return tag === "equal" ? j1 + (i - i1) : (end ? j2 : j1);
        }
      }
      return i >= a.length ? b.length : 0;
    };
    return { ops, at };
  }

  // ------------------------------------------------------------------ tokenizer (= lao_ocr/llm_export.py SmallTok)
  class SmallTok {
    constructor(d) {
      this.pieces = d.pieces; this.special = d.special; this.bytes = d.bytes;
      this.system = d.system; this.gate = d.gate;
      this.id = new Map();
      d.pieces.forEach((p, i) => this.id.set(p, i));
      this.rank = new Map();
      d.merges.forEach(([a, b, c], r) => this.rank.set(a * 65536 + b, [r, c]));
      this.isByte = d.pieces.map((p) => /^<0x[0-9A-F]{2}>$/.test(p));
      this.specialIds = new Set(Object.values(d.special));
    }

    encode(text) {
      let ids = [];
      for (const ch of text.split(" ").join("▁")) {
        const t = this.id.get(ch);
        if (t !== undefined) ids.push(t);
        else for (const b of utf8Encode(ch)) ids.push(this.bytes[b]);
      }
      while (ids.length > 1) {
        let best = null, bi = -1;
        for (let i = 0; i < ids.length - 1; i++) {
          const r = this.rank.get(ids[i] * 65536 + ids[i + 1]);
          if (r !== undefined && (best === null || r[0] < best[0])) { best = r; bi = i; }
        }
        if (best === null) break;
        ids.splice(bi, 2, best[1]);
      }
      return ids;
    }

    decode(ids) {
      let out = "", buf = [];
      const flush = () => { if (buf.length) { out += utf8Decode(buf); buf = []; } };
      for (const i of ids) {
        const p = this.pieces[i];
        if (this.isByte[i]) { buf.push(parseInt(p.slice(3, 5), 16)); continue; }
        flush();
        if (this.specialIds.has(i)) continue;
        out += p.split("▁").join(" ");
      }
      flush();
      return out;
    }

    prefix() {       // constant part of every prompt: cached once
      const S = this.special;
      return [S["<bos>"], S["<start_of_turn>"]].concat(this.encode("user\n" + this.system + "\n\n"));
    }

    rest(user) {
      const S = this.special;
      return this.encode(user.trim()).concat([S["<end_of_turn>"]], this.encode("\n"), [S["<start_of_turn>"]], this.encode("model\n"));
    }
  }

  // ------------------------------------------------------------------ lexicon (= lao_ocr/llm_data.py Lex / Gen)
  class Lex {
    constructor(words) {
      this.rank = new Map();
      this.maxlen = 0;
      words.forEach((w, i) => { const k = lexNorm(w); this.rank.set(k, i); });
      for (const k of this.rank.keys()) if (k.length > this.maxlen) this.maxlen = k.length;
    }
    has(w) { return this.rank.has(w); }
    segment(run) {
      const out = [];
      let i = 0, buf = "";
      while (i < run.length) {
        let hit = false;
        for (let L = Math.min(this.maxlen, run.length - i); L > 1; L--) {
          const w = run.slice(i, i + L);
          if (this.rank.has(w)) {
            if (buf) { out.push([buf, false]); buf = ""; }
            out.push([w, true]); i += L; hit = true;
            break;
          }
        }
        if (!hit) { buf += run[i]; i++; }
      }
      if (buf) out.push([buf, false]);
      return out;
    }
    tokens(line) {
      const toks = [];
      let pos = 0;
      for (const m of line.matchAll(LAO_RUN)) {
        if (m.index > pos) toks.push([line.slice(pos, m.index), false, false]);
        const run = m[0];
        const seg = this.segment(run);
        if (run.length >= 3 && run.length <= 10 && seg.length > 1 && !this.has(run)) toks.push([run, true, false]);
        else for (const [w, inl] of seg) toks.push([w, true, inl]);
        pos = m.index + run.length;
      }
      if (pos < line.length) toks.push([line.slice(pos), false, false]);
      return toks;
    }
    distractors(w, k) {
      const out = new Set();
      for (let i = 0; i < w.length; i++) {
        const c = w[i];
        if (MARKCONF[c]) out.add(w.slice(0, i) + MARKCONF[c] + w.slice(i + 1));
        if (CONF[c]) for (const a of CONF[c]) out.add(w.slice(0, i) + a + w.slice(i + 1));
        if (DROPPABLE.has(c)) out.add(w.slice(0, i) + w.slice(i + 1));
      }
      out.delete(w);
      return [...out].filter((x) => this.rank.has(x)).sort((x, y) => this.rank.get(x) - this.rank.get(y)).slice(0, k);
    }
    real(w) {
      const runs = w.match(LAO_RUN);
      return !!runs && runs.every((r) => this.segment(r).every(([, inl]) => inl));
    }
  }

  // ------------------------------------------------------------------ corrector (= lao_ocr/llm_correct.py)
  class LaoGemmaSmall {
    constructor(ort, session, tokJson, lexWords, opts = {}) {
      this.ort = ort; this.sess = session;
      this.tok = new SmallTok(tokJson);
      this.lex = new Lex(lexWords);
      this.gate = opts.gate || this.tok.gate || 0.95;
      this.maxNew = 40;
      this.cache = null;
      this.yieldFn = opts.yieldFn || null;
    }

    bounds(text) {
      const out = [];
      let p = 0;
      for (const [t, lao, inl] of this.lex.tokens(text)) { out.push([p, p + t.length, lao, inl]); p += t.length; }
      return out;
    }

    static expand(bounds, i1, i2) {
      let s = bounds.filter((b) => b[0] < Math.max(i2, i1 + 1) && b[1] > i1);
      if (!s.length) s = bounds.filter((b) => b[0] <= i1 && i1 <= b[1]);
      return s.length ? [Math.min(...s.map((b) => b[0])), Math.max(...s.map((b) => b[1]))] : [i1, i2];
    }

    slots(beams) {
      const ocr = beams[0];
      const bounds = this.bounds(ocr);
      let spans = [];
      for (const alt of beams.slice(1, 3)) {
        const { ops } = spanMap(ocr, alt);
        for (const [tag, i1, i2] of ops) if (tag !== "equal") spans.push(LaoGemmaSmall.expand(bounds, i1, i2));
      }
      for (const [s, e, lao, inl] of bounds) if (lao && !inl && e - s >= 2) spans.push([s, e]);
      const uniq = [...new Map(spans.map((x) => [x[0] + "," + x[1], x])).values()].sort((x, y) => x[0] - y[0] || x[1] - y[1]);
      const merged = [];
      for (const s of uniq) {
        if (merged.length && s[0] < merged[merged.length - 1][1]) {
          const m = merged[merged.length - 1];
          merged[merged.length - 1] = [m[0], Math.max(m[1], s[1])];
        } else merged.push(s);
      }
      const out = [];
      for (const [a, b] of merged) {
        const ow = ocr.slice(a, b);
        if (!ow.trim() || ow.trim() !== ow || ow.length > 24 || !LETTER.test(ow)) continue;
        const cands = [ow];
        const seen = new Set([normalizeLabel(ow)]);
        for (const alt of beams.slice(1)) {
          const { at } = spanMap(ocr, alt);
          const w = alt.slice(at(a, false), at(b, true)).trim();
          if (w && !seen.has(normalizeLabel(w)) && w.length <= 24 && this.lex.real(w)) { cands.push(w); seen.add(normalizeLabel(w)); }
        }
        if (!ow.includes(" ")) {
          for (const w of this.lex.distractors(ow, 3)) {
            if (!seen.has(normalizeLabel(w))) { cands.push(w); seen.add(normalizeLabel(w)); }
          }
        }
        if (cands.length > 1) out.push([a, b, ow, cands.slice(0, 5)]);
      }
      return out;
    }

    static userText(ocr, slots) {
      const text = [], lists = [];
      let pos = 0;
      slots.forEach(([a, b, , cands], k) => {
        const n = k + 1;
        text.push(ocr.slice(pos, a), `[${n}]`); pos = b;
        lists.push(`[${n}] ` + cands.join(" | "));
      });
      text.push(ocr.slice(pos));
      return "ຂໍ້ຄວາມ: " + text.join("") + "\n" + lists.join("\n");
    }

    async run(ids, pk, pv) {
      const T = this.ort.Tensor;
      const feeds = {
        input_ids: new T("int64", BigInt64Array.from(ids.map((x) => BigInt(x))), [1, ids.length]),
        past_k: pk, past_v: pv
      };
      const r = await this.sess.run(feeds);
      return [r.logits.data, r.present_k, r.present_v];
    }

    async prefixCache() {
      if (this.cache) return this.cache;
      const L = 18, KV = 1, HD = 256;
      const empty = new this.ort.Tensor("float32", new Float32Array(0), [L, 1, KV, 0, HD]);
      const pre = this.tok.prefix();
      const [, k, v] = await this.run(pre, empty, empty);
      this.cache = { k, v, n: pre.length };
      return this.cache;
    }

    /** greedy answer -> {n: [word, p]} (same rule as llm_correct._answer) */
    async answer(user) {
      const { k: k0, v: v0 } = await this.prefixCache();
      let k = k0, v = v0;
      let x = this.tok.rest(user);
      const S = this.tok.special;
      const stop = new Set([S["<eos>"], S["<end_of_turn>"], S["<pad>"]]);
      const ids = [], lps = [];
      for (let step = 0; step < this.maxNew; step++) {
        const [lg, nk, nv] = await this.run(x, k, v);
        if (k !== k0) { k.dispose && k.dispose(); v.dispose && v.dispose(); }
        k = nk; v = nv;
        let m = -Infinity, t = 0;
        for (let i = 0; i < lg.length; i++) if (lg[i] > m) { m = lg[i]; t = i; }
        let s = 0;
        for (let i = 0; i < lg.length; i++) s += Math.exp(lg[i] - m);
        if (stop.has(t)) break;
        ids.push(t); lps.push(-Math.log(s)); x = [t];
      }
      if (k !== k0) { k.dispose && k.dispose(); v.dispose && v.dispose(); }
      let text = "";
      const spans = [];
      for (let j = 0; j < ids.length; j++) {
        const nxt = this.tok.decode(ids.slice(0, j + 1));
        spans.push([text.length, nxt.length, lps[j]]);
        text = nxt;
      }
      const ans = {};
      for (const m of text.matchAll(ANS)) {
        const s0 = m.index, e0 = m.index + m[0].length;
        let lp = 0;
        for (const [s, e, l] of spans) if (e > s0 && s < e0) lp += l;
        ans[parseInt(m[1], 10)] = [m[2].trim(), Math.exp(lp)];
      }
      return { ans, text };
    }

    /** nbests: per line the beam texts, best first -> {lines, changes: [[old, new, p]]} */
    async correct(nbests, onProgress) {
      const raw = nbests.map((nb) => nb.map((x) => (Array.isArray(x) ? x[0] : x)));
      const lines = raw.map((nb) => nb.map(normalizeLabel));
      const jobs = [];
      lines.forEach((beams, li) => {
        if (!beams.length || !LETTER.test(beams[0])) return;
        const sl = this.slots(beams);
        for (let k = 0; k < sl.length; k += MAX_SLOTS) jobs.push([li, sl.slice(k, k + MAX_SLOTS)]);
      });
      const out = raw.map((b) => (b.length ? b[0] : ""));
      const edits = new Map();
      const changes = [];
      for (let ji = 0; ji < jobs.length; ji++) {
        const [li, sl] = jobs[ji];
        const { ans } = await this.answer(LaoGemmaSmall.userText(lines[li][0], sl));
        sl.forEach(([a, b, ow, cands], k) => {
          const [w, p] = ans[k + 1] || ["keep", 1.0];
          if (w !== "keep" && cands.includes(w) && w !== ow && p >= this.gate) {
            if (!edits.has(li)) edits.set(li, []);
            edits.get(li).push([a, b, w]);
            changes.push([ow, w, p]);
          }
        });
        if (onProgress) onProgress(ji + 1, jobs.length);
        if (this.yieldFn) await this.yieldFn();
      }
      for (const [li, ed] of edits) {
        let s = lines[li][0];
        for (const [a, b, w] of ed.sort((x, y) => y[0] - x[0] || y[1] - x[1])) s = s.slice(0, a) + w + s.slice(b);
        out[li] = s;
      }
      return { lines: out, changes, prompts: jobs.length };
    }
  }

  const api = { LaoGemmaSmall, SmallTok, Lex, normalizeLabel, opcodes, spanMap };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.LaoGemmaSmall = LaoGemmaSmall;
})(typeof globalThis !== "undefined" ? globalThis : this);
