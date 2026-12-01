/*
 * Lao syllable-structure checker — JS port of lao_ocr/lao_syllable.py (keep the two in sync).
 * Finds words a person should check; it never changes the text.
 *
 *   [lead vowel ເແໂໄໃ] initial [ຼ] [cluster ວ] [upper/lower vowel] [tone] [ າ ະ ຳ ຽ ] [final [ະ]] [໌]
 *   Standard typing order: vowel THEN tone (ກິ່ນ, not ກ່ິນ).
 *
 * suspectSpans(text, { lex: Map(word -> rank), badForms: Set, unknown: true })
 *   -> [{ start, end, kind, suggestions }]   kind: 'bad' | 'typo' | 'cut' | 'unknown'
 * Works as a browser global (window.LaoSyllable) and as a CommonJS module (React Native).
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.LaoSyllable = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const C = "ກຂຄງຈສຊຍດຕຖທນບປຜຝພຟມຢຣລວຫອຮໜໝ";
  const LEADS = "ເແໂໄໃ";
  const UP = "ັິີຶືົໍ";
  const LOW = "ຸູ";
  const TONES = "່້໊໋";
  const MARKS = UP + LOW + TONES + "ະາຳຽຼ໌";
  const c = `[${C}]`;
  const t = `[${TONES}]`;
  const core =
    `(?:ົ${t}?າ` +             // ເCົາ
    `|ັ${t}?ຽ` +               // old spelling ເCັຽ
    `|ັ${t}?(?=${c})` +        // ັ needs a following consonant
    `|ົ${t}?(?=${c})` +
    `|[ິີຶືຸູໍ]${t}?` +
    `|${t}?(?:າະ?|ະ|ຳ|ຽ)` +
    `|${t}?)`;
  const SYL = `[${LEADS}]?(?:ຫ[ງຍນມລວຣ]|${c})ຼ?(?:ວ(?=[${TONES}າ]))?${core}(?:[ອວຍ]ະ|${c})?໌?`;
  const RUN = new RegExp(`[${C}${LEADS}${MARKS}]+`, "g");
  const OLD_AM = new RegExp(`ໍ([${TONES}]?)າ`, "g");
  // one whole syllable; a ັ / ົ lookahead may also be satisfied by the END of the piece, and is then
  // checked against the real next character of the word (see _sylLenOk)
  const SYL_PIECE = new RegExp(`^(?:${SYL.split(`(?=${c})`).join(`(?=${c}|$)`)})$`);
  const OPEN_END = new RegExp(`[ັົ][${TONES}]?$`);

  function norm(s) {
    return s.replace(/[​‌‍]/g, "").normalize("NFC").replace(OLD_AM, (_, tn) => tn + "ຳ");
  }

  function _sylLenOk(s, i, L) {
    const piece = s.slice(i, i + L);
    if (!SYL_PIECE.test(piece)) return false;
    if (OPEN_END.test(piece)) {
      const next = s[i + L];
      return !!next && C.includes(next);
    }
    return true;
  }

  // valid = the token splits into syllables (dynamic programming over positions: no exponential backtracking)
  const _validCache = new Map();
  function valid(token) {
    const s = norm(token);
    const hit = _validCache.get(s);
    if (hit !== undefined) return hit;
    const n = s.length;
    const reach = new Uint8Array(n + 1);
    reach[0] = 1;
    for (let i = 0; i < n; i++) {
      if (!reach[i]) continue;
      for (let L = 1; L <= Math.min(9, n - i); L++) if (!reach[i + L] && _sylLenOk(s, i, L)) reach[i + L] = 1;
    }
    const ok = !!reach[n];
    if (_validCache.size > 50000) _validCache.clear();
    _validCache.set(s, ok);
    return ok;
  }

  function prefixOk(token) {
    if (valid(token)) return true;
    for (const tail of ["ນ", "ກ", "າ", "ກາ", "ອນ", "ຍ"]) if (valid(token + tail)) return true;
    return false;
  }

  function* _edits(tok) {
    const n = tok.length;
    if (tok.includes("ເເ")) yield [tok.replace(/ເເ/g, "ແ"), 0.5];
    for (let i = 0; i < n; i++) {
      const ch = tok[i];
      if (!MARKS.includes(ch) && !LEADS.includes(ch)) continue;
      const rest = tok.slice(0, i) + tok.slice(i + 1);
      yield [rest, 3];
      for (let j = Math.max(0, i - 3); j < Math.min(n, i + 4); j++) {
        if (j !== i) yield [rest.slice(0, j) + ch + rest.slice(j), Math.abs(j - i) === 1 ? 1 : 2];
      }
      if (TONES.includes(ch)) {
        for (const tn of TONES) if (tn !== ch) yield [tok.slice(0, i) + tn + tok.slice(i + 1), 2.5];
      }
    }
  }

  function segment(run, lex, maxLen) {
    const out = [];
    let i = 0;
    let buf = "";
    while (i < run.length) {
      let hit = 0;
      for (let L = Math.min(maxLen, run.length - i); L >= 2; L--) {
        if (lex.has(run.slice(i, i + L))) { hit = L; break; }
      }
      if (hit) {
        if (buf) { out.push([buf, false]); buf = ""; }
        out.push([run.slice(i, i + hit), true]);
        i += hit;
      } else {
        buf += run[i];
        i++;
      }
    }
    if (buf) out.push([buf, false]);
    return out;
  }

  function _coverage(s, lex, maxLen) {
    if (!lex || !s) return 0;
    let k = 0;
    for (const [w, ok] of segment(s, lex, maxLen)) if (ok) k += w.length;
    return k / s.length;
  }

  function repairs(token, lex, limit = 3) {
    const tok = norm(token);
    const best = new Map();
    for (const [e, cost] of _edits(tok)) {
      if (e && e !== tok && valid(e) && cost < (best.get(e) ?? 9)) best.set(e, cost);
    }
    let items = [...best.entries()];
    if (items.some(([, cst]) => cst < 3)) items = items.filter(([, cst]) => cst < 3);   // move a mark, don't delete it
    const maxLen = lex ? _maxLen(lex) : 0;
    items.sort((a, b) => {
      if (lex) {
        const d = Math.round(_coverage(b[0], lex, maxLen) * 1000) - Math.round(_coverage(a[0], lex, maxLen) * 1000);
        if (d) return d;
      }
      return a[1] - b[1];
    });
    return items.slice(0, limit).map(([e]) => e);
  }

  const _maxLenCache = new WeakMap();
  function _maxLen(lex) {
    let m = _maxLenCache.get(lex);
    if (m === undefined) {
      m = 2;
      for (const w of lex.keys()) if (w.length > m) m = w.length;
      m = Math.min(m, 20);
      _maxLenCache.set(lex, m);
    }
    return m;
  }

  // {normalised word -> rank}: the app lexicon still has old spellings such as ນໍ້າ
  const _lexMaps = new WeakMap();
  function lexMap(lex) {
    if (!lex) return null;
    let m = _lexMaps.get(lex);
    if (!m) {
      m = new Map();
      for (const [w, r] of lex) {
        const k = norm(w);
        if (!m.has(k) || r < m.get(k)) m.set(k, r);
      }
      _lexMaps.set(lex, m);
    }
    return m;
  }

  // normalised misspelling set + candidate lengths (+1: raw text may spell ຳ as ໍາ)
  const _badPrep = new WeakMap();
  function _prepBad(badForms) {
    let v = _badPrep.get(badForms);
    if (!v) {
      const set = new Set([...badForms].map(norm));
      const lens = new Set();
      for (const b of set) { lens.add(b.length); lens.add(b.length + 1); }
      v = { set, lens: [...lens].sort((a, b) => b - a) };
      _badPrep.set(badForms, v);
    }
    return v;
  }

  // known misspellings inside a token; a form that is itself a dictionary word is never flagged
  function _typos(tok, badForms, words) {
    if (!badForms || !badForms.size) return [];
    const { set, lens } = _prepBad(badForms);
    const out = [];
    let i = 0;
    while (i < tok.length) {
      let hit = 0;
      if (!MARKS.includes(tok[i])) {
        for (const L of lens) {
          if (i + L <= tok.length && (i + L === tok.length || !MARKS.includes(tok[i + L]))) {
            const k = norm(tok.slice(i, i + L));
            if (set.has(k) && !(words && words.has(k))) {
              hit = L;
              break;
            }
          }
        }
      }
      if (hit) { out.push([i, i + hit]); i += hit; } else i++;
    }
    return out;
  }

  const SWAPS = { "ຫ": "ໝໜ", "່": "້", "້": "່", "ິ": "ີ", "ີ": "ິ", "ຸ": "ູ", "ູ": "ຸ" };
  function _typoFixes(w, lex) {
    if (!lex) return [];
    w = norm(w);
    const cands = new Set();
    for (let i = 1; i <= w.length; i++) for (const m of TONES + "ັິີຶືຸູົໍ") cands.add(w.slice(0, i) + m + w.slice(i));
    for (let i = 0; i < w.length; i++) {
      for (const r of SWAPS[w[i]] || "") cands.add(w.slice(0, i) + r + w.slice(i + 1));
      if (MARKS.includes(w[i])) cands.add(w.slice(0, i) + w.slice(i + 1));
    }
    return [...cands].filter((x) => lex.has(x)).sort((a, b) => lex.get(a) - lex.get(b)).slice(0, 3);
  }

  function suspectSpans(text, opts = {}) {
    const lex = opts.lex && opts.lex.size ? opts.lex : null;
    const badForms = opts.badForms || null;
    const unknown = opts.unknown !== false;
    const maxLen = lex ? _maxLen(lex) : 0;
    const words = lexMap(lex);
    const out = [];
    let pos = 0;
    for (const line of text.split("\n")) {
      RUN.lastIndex = 0;
      let m;
      while ((m = RUN.exec(line)) !== null) {
        const a = m.index;
        const b = a + m[0].length;
        const tok = m[0];
        if (valid(tok)) {
          const typo = _typos(tok, badForms, words);
          for (const [x, y] of typo) {
            out.push({ start: pos + a + x, end: pos + a + y, kind: "typo", suggestions: _typoFixes(tok.slice(x, y), words) });
          }
          if (unknown && lex && !typo.length) {
            let i = a;
            for (const [w, ok] of segment(tok, lex, maxLen)) {
              if (!ok && w.length >= 2 && [...w].some((ch) => C.includes(ch))) {
                out.push({ start: pos + i, end: pos + i + w.length, kind: "unknown", suggestions: [] });
              }
              i += w.length;
            }
          }
          continue;
        }
        const atEnd = !line.slice(b).trim();
        const atStart = !line.slice(0, a).trim();
        if ((atEnd && prefixOk(tok)) || (atStart && MARKS.includes(tok[0]))) {
          out.push({ start: pos + a, end: pos + b, kind: "cut", suggestions: [] });
        } else {
          out.push({ start: pos + a, end: pos + b, kind: "bad", suggestions: repairs(tok, lex, 3) });
        }
      }
      pos += line.length + 1;
    }
    return out;
  }

  const LABELS = {
    lo: { bad: "ສະຫຼະ/ວັນນະຍຸດ ວາງຜິດບ່ອນ", typo: "ຄຳທີ່ມັກສະກົດຜິດ", cut: "ຄຳຖືກຕັດ/ບໍ່ຄົບ", unknown: "ບໍ່ມີໃນວັດຈະນານຸກົມ (ອາດເປັນຊື່)" },
    th: { bad: "สระ/วรรณยุกต์วางผิดที่", typo: "คำที่มักสะกดผิด", cut: "คำถูกตัด/ไม่ครบ", unknown: "ไม่มีในพจนานุกรม (อาจเป็นชื่อ)" },
    en: { bad: "Mark in impossible position", typo: "Common misspelling", cut: "Word cut at line edge", unknown: "Not in dictionary (maybe a name)" }
  };
  const COLORS = {
    bad: { bg: "#fecaca", line: "#dc2626" },
    typo: { bg: "#fed7aa", line: "#ea580c" },
    cut: { bg: "#e9d5ff", line: "#7c3aed" },
    unknown: { bg: "#fef9c3", line: "#ca8a04" }
  };

  return { valid, prefixOk, repairs, suspectSpans, segment, norm, lexMap, LABELS, COLORS };
});
