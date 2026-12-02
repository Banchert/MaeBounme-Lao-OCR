/**
 * Real 100% Offline Lao + Thai + English OCR Engine for Android & iOS
 * Powered by onnxruntime-react-native + pure-JS jpeg-js pixel decoder:
 *  - Detector : PP-OCRv6 DB Detector (det.onnx)
 *  - Lao Model: MaeBounme Lao-OCR Round 20 (full document pages, 343 fonts) (rec.onnx, Apache-2.0)
 *  - Thai Model: MaeBounme Thai Print R2 + Siam Rath Tripitaka (thai_rec.onnx, Apache-2.0)
 */
import { Asset } from "expo-asset";
import * as FileSystem from "expo-file-system";
import * as ImageManipulator from "expo-image-manipulator";
import { Buffer } from "buffer";
import { beamDecodeCTC, beamDecodeNBest, CompactCharLM } from "./charLm";
// Optional small Gemma word checker (JS port shared with the Chrome extension: lao_gemma_small.js)
const { LaoGemmaSmall } = require("./laoGemmaSmall.js");
import { GEMMA_ASSETS } from "./gemmaAssets";
/** false in the light app (built with APP_VARIANT=lite) */
export const GEMMA_AVAILABLE = GEMMA_ASSETS !== null;

// eslint-disable-next-line @typescript-eslint/no-var-requires
const jpeg = require("jpeg-js");
// eslint-disable-next-line @typescript-eslint/no-var-requires
const laoLexiconData: { w?: string[] } = require("../../assets/models/lao_lexicon.json");

const LAO_CONFUSABLES: Record<string, string[]> = {
  "ຂ": ["ຊ"],
  "ຊ": ["ຂ"],
  "ບ": ["ປ"],
  "ປ": ["ບ"],
  "ຜ": ["ຝ"],
  "ຝ": ["ຜ"],
  "ພ": ["ຟ"],
  "ຟ": ["ພ"],
  "ຄ": ["ດ"],
  "ດ": ["ຄ", "ຕ"],
  "ຕ": ["ດ"],
  "ທ": ["ຫ"],
  "ຫ": ["ທ"],
  "ນ": ["ມ"],
  "ມ": ["ນ"],
  "ງ": ["າ"],
  "າ": ["ງ"],
  "ໂ": ["ໃ", "ໄ"],
  "ໃ": ["ໄ", "ໂ"],
  "ໄ": ["ໃ", "ໂ"],
  "່": ["້"],
  "້": ["່"],
  "ຸ": ["ູ"],
  "ູ": ["ຸ"]
};
const LAO_INSERT_MARKS = ["ຸ", "ູ", "່", "້", "ັ", "ົ", "ິ", "ີ", "ຶ", "ື"];
const RE_LAO_CONS = /^[\u0E81-\u0EAE]$/;
const RE_LAO_TOP_VOWEL = /^[\u0EB1\u0EB4-\u0EB7\u0EBB]$/;

let laoLexMap: Map<string, number> | null = null;
function getLaoLexicon(): Map<string, number> {
  if (!laoLexMap) {
    laoLexMap = new Map<string, number>();
    const words = laoLexiconData?.w || [];
    for (let i = 0; i < words.length; i++) {
      laoLexMap.set(words[i], i);
    }
  }
  return laoLexMap;
}

// ---- words to check (laoSyllable.js = JS port of lao_ocr/lao_syllable.py; keep in sync with the extension copy)
export type SyllableSpan = { start: number; end: number; kind: "bad" | "typo" | "cut" | "unknown"; suggestions: string[] };
const LaoSyllable = require("./laoSyllable.js");
let laoBadForms: Set<string> | null = null;

export const SYLLABLE_LABELS: Record<string, Record<string, string>> = LaoSyllable.LABELS;
export const SYLLABLE_COLORS: Record<string, { bg: string; line: string }> = LaoSyllable.COLORS;

/** Impossible vowel/tone positions, known misspellings, words cut at the line edge, words not in the
 *  dictionary — offsets into `text`; nothing is changed. */
export function findSyllableSuspects(text: string, unknown = true): SyllableSpan[] {
  if (!text) return [];
  try {
    if (!laoBadForms) laoBadForms = new Set<string>(require("../../assets/models/lao_badforms.json"));
    return LaoSyllable.suspectSpans(text, { lex: getLaoLexicon(), badForms: laoBadForms, unknown });
  } catch (_) {
    return [];
  }
}

function repairLaoToken(tok: string, lex: Map<string, number>): string {
  if (tok.length < 2 || tok.length > 14 || lex.has(tok)) return tok;
  let bestWord = tok;
  let bestScore = Infinity;

  // 1) Visual confusable 1-char substitutions (especially ຂ↔ຊ, ບ↔ປ, ຜ↔ຝ, ພ↔ຟ, ່↔້, ຸ↔ູ)
  for (let i = 0; i < tok.length; i++) {
    const alts = LAO_CONFUSABLES[tok[i]];
    if (!alts) continue;
    for (const alt of alts) {
      const cand = tok.slice(0, i) + alt + tok.slice(i + 1);
      const rank = lex.get(cand);
      if (rank !== undefined && rank < 22000) {
        const penalty = (tok[i] === "ຂ" || tok[i] === "ຊ") ? 0 : 1200;
        const score = rank + penalty;
        if (score < bestScore) {
          bestScore = score;
          bestWord = cand;
        }
      }
    }
  }

  // 2) Missing bottom vowel (ຸ ູ) or tall tone/top mark (່ ້ ັ ົ ິ ີ ຶ ື)
  for (let i = 0; i < tok.length; i++) {
    const ch = tok[i];
    const next = tok[i + 1] || "";
    if (!RE_LAO_CONS.test(ch) && !RE_LAO_TOP_VOWEL.test(ch)) continue;
    const marks = RE_LAO_TOP_VOWEL.test(ch) ? ["່", "້"] : LAO_INSERT_MARKS;
    for (const m of marks) {
      if (next === m) continue;
      const cand = tok.slice(0, i + 1) + m + tok.slice(i + 1);
      const rank = lex.get(cand);
      if (rank !== undefined && rank < 10000) {
        const score = rank + 2500;
        if (score < bestScore) {
          bestScore = score;
          bestWord = cand;
        }
      }
    }
  }

  return bestWord;
}

/** Keyboard-style predictive Lao word suggestions from the 33,604-word Master Lexicon */
export function suggestLaoWords(rawWord: string, limit = 6): string[] {
  const tok = (rawWord || "").trim();
  const lex = getLaoLexicon();
  if (!lex.size || tok.length < 1) return [];

  const cands = new Map<string, number>();
  const add = (w: string, score: number) => {
    if (w === tok) return;
    const prev = cands.get(w);
    if (prev === undefined || score < prev) cands.set(w, score);
  };

  // 1) Confusable consonant/mark swaps (ຂ↔ຊ, ບ↔ປ, ່↔້, ຸ↔ູ...)
  for (let i = 0; i < tok.length; i++) {
    const alts = LAO_CONFUSABLES[tok[i]];
    if (!alts) continue;
    for (const alt of alts) {
      const w = tok.slice(0, i) + alt + tok.slice(i + 1);
      const r = lex.get(w);
      if (r !== undefined) add(w, r + (tok[i] === "ຂ" || tok[i] === "ຊ" ? 0 : 800));
    }
  }

  // 2) Missing bottom vowel (ຸ ູ) or top/tone mark (່ ້ ັ ົ ິ ີ ຶ ື)
  for (let i = 0; i < tok.length; i++) {
    const ch = tok[i];
    if (!RE_LAO_CONS.test(ch) && !RE_LAO_TOP_VOWEL.test(ch)) continue;
    const marks = RE_LAO_TOP_VOWEL.test(ch) ? ["່", "້"] : LAO_INSERT_MARKS;
    for (const m of marks) {
      const w = tok.slice(0, i + 1) + m + tok.slice(i + 1);
      const r = lex.get(w);
      if (r !== undefined) add(w, r + 1500);
    }
  }

  // 3) Extra mark deletion (1-char drop)
  if (tok.length >= 3) {
    for (let i = 0; i < tok.length; i++) {
      const w = tok.slice(0, i) + tok.slice(i + 1);
      const r = lex.get(w);
      if (r !== undefined) add(w, r + 2200);
    }
  }

  // 4) Keyboard prefix autocomplete (if fewer than limit candidates found)
  if (cands.size < limit && tok.length >= 2) {
    const words = laoLexiconData?.w || [];
    for (let i = 0; i < words.length && cands.size < limit * 3; i++) {
      const w = words[i];
      if (w.length > tok.length && w.startsWith(tok)) {
        add(w, i + 4000);
      }
    }
  }

  return Array.from(cands.entries())
    .sort((a, b) => a[1] - b[1])
    .slice(0, limit)
    .map(([w]) => w);
}

/** Find non-dictionary Lao words in OCR output that have strong keyboard fix suggestions */
export function findSuspectLaoWords(text: string, maxItems = 10): { word: string; suggestions: string[] }[] {
  const lex = getLaoLexicon();
  if (!lex.size) return [];
  const seen = new Set<string>();
  const out: { word: string; suggestions: string[] }[] = [];
  const matches = text.match(/[\u0E80-\u0EFF]{2,14}/g) || [];
  for (const w of matches) {
    if (seen.has(w) || lex.has(w)) continue;
    seen.add(w);
    const sug = suggestLaoWords(w, 4);
    if (sug.length > 0) {
      out.push({ word: w, suggestions: sug });
      if (out.length >= maxItems) break;
    }
  }
  return out;
}

function correctLaoLine(line: string): string {
  const lex = getLaoLexicon();
  if (!lex.size || !/[\u0E80-\u0EFF]/.test(line)) return line;
  return line.replace(/[\u0E80-\u0EFF]{2,}/g, (span) => {
    if (lex.has(span)) return span;
    if (span.length <= 12) return repairLaoToken(span, lex);
    // Greedy longest-match segmentation for unspaced Lao text; repair short unknown chunks
    let out = "";
    let i = 0;
    while (i < span.length) {
      let matched = "";
      const maxL = Math.min(14, span.length - i);
      for (let len = maxL; len >= 2; len--) {
        const sub = span.slice(i, i + len);
        if (lex.has(sub)) {
          matched = sub;
          break;
        }
      }
      if (matched) {
        out += matched;
        i += matched.length;
      } else {
        // Collect unknown residual until next known word starts
        let j = i + 1;
        while (j < span.length && j - i < 10) {
          let foundNext = false;
          for (let len = Math.min(10, span.length - j); len >= 3; len--) {
            if (lex.has(span.slice(j, j + len))) {
              foundNext = true;
              break;
            }
          }
          if (foundNext) break;
          j++;
        }
        const chunk = span.slice(i, j);
        out += repairLaoToken(chunk, lex);
        i = j;
      }
    }
    return out;
  });
}

export type OcrModelMode = "lao" | "lao+en" | "thai";
export type OutputFormatMode = "plain" | "markdown";

export interface OcrResult {
  text: string;
  lineCount: number;
  ms: number;
  avgConf: number;
  /** Map of low-confidence words (< 85% CTC confidence) -> lowest confidence percentage (0-100) */
  lowConfWords: Record<string, number>;
  /** words changed by the Gemma word checker (null = not used / not available) */
  gemmaChanges?: number | null;
}

interface RawRGBA {
  width: number;
  height: number;
  data: Uint8Array;
}

interface DetectedLine {
  box: [number, number, number, number];
  /** tight detector box (before padding), used for mark merging / faint filtering / layout */
  core?: [number, number, number, number];
  /** visual row index (cells of one row: title + page number, two halves of a verse line) */
  row?: number;
  /** Smoothed per-column top/bottom Y in image coordinates for wavy/tilted line dewarping */
  colTop?: Float32Array;
  colBot?: Float32Array;
  /** centre line of the detector component: [centre x, centre y, slope dy/dx, text height] (row ordering) */
  mid?: [number, number, number, number];
}

class MobileLaoOcrEngine {
  private detSession: any = null;
  private recSession: any = null;
  private thaiRecSession: any = null;
  private chars: string[] = [];
  private thaiChars: string[] = [];
  private ready = false;
  private thaiReady = false;
  private lastConf = 0;
  private lastLowConfWords: Record<string, number> = {};
  private charLM: CompactCharLM | null = null;
  private gemma: any = null;
  private gemmaErr: string | null = null;
  private nb: Map<string, string[]> | null = null;

  /** Load the small Gemma word checker (133 MB, on first use only). Never throws: OCR works without it. */
  async ensureGemma(): Promise<any> {
    if (this.gemma || this.gemmaErr) return this.gemma;
    try {
      const ort = require("onnxruntime-react-native");
      if (!GEMMA_ASSETS) throw new Error("light app: no Gemma");
      const asset = Asset.fromModule(GEMMA_ASSETS.model);
      await asset.downloadAsync();
      const sess = await ort.InferenceSession.create(asset.localUri!);
      const tok = GEMMA_ASSETS.tokenizer;
      this.gemma = new LaoGemmaSmall(ort, sess, tok, laoLexiconData.w || [],
        // gate 0.90 (tokenizer default 0.95): on the A4 sweep +4.6 pts of fixable errors fixed for +0.4 pts harmed
        { gate: 0.9, yieldFn: () => new Promise((r) => setTimeout(r, 0)) });
    } catch (e: any) {
      this.gemmaErr = String(e?.message || e);
      console.warn("Gemma word checker not loaded:", e);
    }
    return this.gemma;
  }

  async init(): Promise<void> {
    if (this.ready) return;
    const ort = require("onnxruntime-react-native");

    const dictAsset = Asset.fromModule(require("../../assets/models/rec_dict.txt"));
    const detAsset = Asset.fromModule(require("../../assets/models/det.onnx"));
    const recAsset = Asset.fromModule(require("../../assets/models/rec.onnx"));
    const lmAsset = Asset.fromModule(require("../../assets/models/lao_charlm_mobile.bin"));
    await Promise.all([dictAsset.downloadAsync(), detAsset.downloadAsync(), recAsset.downloadAsync(), lmAsset.downloadAsync()]);

    const dictText = await FileSystem.readAsStringAsync(dictAsset.localUri!);
    this.chars = ["", ...dictText.split(/\r?\n/).filter(Boolean), " "];

    try {
      const lmB64 = await FileSystem.readAsStringAsync(lmAsset.localUri!, { encoding: FileSystem.EncodingType.Base64 });
      this.charLM = new CompactCharLM(Buffer.from(lmB64, "base64"));
    } catch (_) {
      this.charLM = null;
    }

    this.detSession = await ort.InferenceSession.create(detAsset.localUri!);
    this.recSession = await ort.InferenceSession.create(recAsset.localUri!);
    this.ready = true;
  }

  async ensureThaiModel(): Promise<void> {
    if (this.thaiReady) return;
    const ort = require("onnxruntime-react-native");
    const dictAsset = Asset.fromModule(require("../../assets/models/thai_rec_dict.txt"));
    const recAsset = Asset.fromModule(require("../../assets/models/thai_rec.onnx"));
    await Promise.all([dictAsset.downloadAsync(), recAsset.downloadAsync()]);
    const dictText = await FileSystem.readAsStringAsync(dictAsset.localUri!);
    this.thaiChars = ["", ...dictText.split(/\r?\n/).filter(Boolean), " "];
    this.thaiRecSession = await ort.InferenceSession.create(recAsset.localUri!);
    this.thaiReady = true;
  }

  /** Rotate & resize image to high-res JPEG (1600px, 96%), decode RGBA, and apply gentle shape-preserving clarity boost */
  async decodeUriToRGBA(uri: string, rotateDeg = 0): Promise<RawRGBA> {
    const actions: ImageManipulator.Action[] = [];
    if (rotateDeg % 360 !== 0) actions.push({ rotate: rotateDeg });
    actions.push({ resize: { width: 1600 } });
    const res = await ImageManipulator.manipulateAsync(uri, actions, {
      compress: 0.96,
      format: ImageManipulator.SaveFormat.JPEG,
      base64: true
    });
    const rawBuf = Buffer.from(res.base64 || "", "base64");
    const decoded = jpeg.decode(rawBuf, { useTArray: true, formatAsRGBA: true });
    const raw: RawRGBA = { width: decoded.width, height: decoded.height, data: decoded.data };
    this.gentleEnhanceForOcr(raw);
    return raw;
  }

  /**
   * Gentle, shape-preserving clarity enhancement for blurry / low-contrast phone photos:
   *  1) Mild percentile contrast stretch (only if image is low-contrast)
   *  2) Auto blur check + thresholded 3x3 unsharp mask (sharpens blurry edges WITHOUT distorting glyph shapes)
   */
  private gentleEnhanceForOcr(img: RawRGBA): void {
    const { width: W, height: H, data } = img;
    const n = W * H;
    if (n < 64) return;

    const lum = new Uint8Array(n);
    const hist = new Uint32Array(256);
    for (let i = 0; i < n; i++) {
      const p = i * 4;
      const y = (0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2] + 0.5) | 0;
      lum[i] = y;
      hist[y]++;
    }

    // 1) Mild contrast stretch only if washed out / dim (preserves smooth anti-aliasing)
    let lo = 0, hi = 255, acc = 0;
    for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= n * 0.015) { lo = v; break; } }
    acc = 0;
    for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= n * 0.94) { hi = v; break; } }
    const span = hi - lo;
    const doStretch = span > 24 && span < 210;
    const scale = doStretch ? 255 / span : 1;

    // 2) Estimate sharpness (sampled Laplacian energy) to adapt unsharp strength gently
    let lapSum = 0, lapCnt = 0;
    const step = Math.max(2, Math.floor(Math.min(W, H) / 160));
    for (let y = 1; y < H - 1; y += step) {
      const row = y * W;
      for (let x = 1; x < W - 1; x += step) {
        const idx = row + x;
        const lap = Math.abs(4 * lum[idx] - lum[idx - 1] - lum[idx + 1] - lum[idx - W] - lum[idx + W]);
        lapSum += lap;
        lapCnt++;
      }
    }
    const avgLap = lapCnt > 0 ? lapSum / lapCnt : 10;
    // Blurry photo (low avgLap) -> slightly firmer unsharp (0.70); sharp photo -> very gentle (0.30)
    const sharpAmt = avgLap < 7.5 ? 0.70 : avgLap < 13 ? 0.48 : 0.28;

    // Apply thresholded 3x3 unsharp mask to luminance delta (keeps natural glyph thickness & shape!)
    for (let y = 1; y < H - 1; y++) {
      const row = y * W;
      for (let x = 1; x < W - 1; x++) {
        const idx = row + x;
        const c = lum[idx];
        const blur = (
          lum[idx - W - 1] + lum[idx - W] + lum[idx - W + 1] +
          lum[idx - 1]     + c            + lum[idx + 1] +
          lum[idx + W - 1] + lum[idx + W] + lum[idx + W + 1]
        ) / 9;
        const diff = c - blur;
        let outY = c;
        if (Math.abs(diff) > 4) {
          outY = c + diff * sharpAmt;
        }
        if (doStretch) {
          outY = (outY - lo) * scale;
        }
        const delta = Math.max(0, Math.min(255, Math.round(outY))) - c;
        if (delta !== 0) {
          const p = idx * 4;
          data[p]     = Math.max(0, Math.min(255, data[p] + delta));
          data[p + 1] = Math.max(0, Math.min(255, data[p + 1] + delta));
          data[p + 2] = Math.max(0, Math.min(255, data[p + 2] + delta));
        }
      }
    }
  }

  /** Bilinear sample RGB from a sub-rectangle into target (dstW, dstH) NCHW Float32Array */
  private cropResizeToNCHW(
    img: RawRGBA,
    sx: number,
    sy: number,
    sw: number,
    sh: number,
    dstW: number,
    dstH: number,
    mode: "det" | "rec"
  ): Float32Array {
    const out = new Float32Array(3 * dstH * dstW);
    const plane = dstH * dstW;
    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];
    const { width: W, height: H, data } = img;

    for (let y = 0; y < dstH; y++) {
      const fy = sy + ((y + 0.5) * sh) / dstH - 0.5;
      const y0 = Math.max(0, Math.min(H - 1, Math.floor(fy)));
      const y1 = Math.min(H - 1, y0 + 1);
      const wy = Math.max(0, Math.min(1, fy - y0));

      for (let x = 0; x < dstW; x++) {
        const fx = sx + ((x + 0.5) * sw) / dstW - 0.5;
        const x0 = Math.max(0, Math.min(W - 1, Math.floor(fx)));
        const x1 = Math.min(W - 1, x0 + 1);
        const wx = Math.max(0, Math.min(1, fx - x0));

        const i00 = (y0 * W + x0) * 4;
        const i10 = (y0 * W + x1) * 4;
        const i01 = (y1 * W + x0) * 4;
        const i11 = (y1 * W + x1) * 4;

        const w00 = (1 - wx) * (1 - wy);
        const w10 = wx * (1 - wy);
        const w01 = (1 - wx) * wy;
        const w11 = wx * wy;

        const r = (data[i00] * w00 + data[i10] * w10 + data[i01] * w01 + data[i11] * w11) / 255;
        const g = (data[i00 + 1] * w00 + data[i10 + 1] * w10 + data[i01 + 1] * w01 + data[i11 + 1] * w11) / 255;
        const b = (data[i00 + 2] * w00 + data[i10 + 2] * w10 + data[i01 + 2] * w01 + data[i11 + 2] * w11) / 255;

        const idx = y * dstW + x;
        if (mode === "det") {
          // BGR channel order, as the PaddleOCR detector, the Python runtime and the Chrome extension use
          out[idx] = (b - mean[0]) / std[0];
          out[plane + idx] = (g - mean[1]) / std[1];
          out[2 * plane + idx] = (r - mean[2]) / std[2];
        } else {
          // recognizer was trained on GREY lines replicated to 3 channels (lao_ocr/core.py preprocess)
          const v = (0.299 * r + 0.587 * g + 0.114 * b - 0.5) / 0.5;
          out[idx] = v;
          out[plane + idx] = v;
          out[2 * plane + idx] = v;
        }
      }
    }
    return out;
  }

  /** Dewarp & crop a tilted or wavy text line along its smoothed column centerline into NCHW Float32Array */
  private cropDewarpToNCHW(img: RawRGBA, line: DetectedLine, dstW: number, dstH: number): Float32Array {
    const [x1, y1, x2, y2] = line.box;
    const sw = Math.max(1, x2 - x1);
    const sh = Math.max(1, y2 - y1);
    if (!line.colTop || !line.colBot || line.colTop.length < 2) {
      return this.cropResizeToNCHW(img, x1, y1, sw, sh, dstW, dstH, "rec");
    }

    const out = new Float32Array(3 * dstH * dstW);
    const plane = dstH * dstW;
    const { width: W, height: H, data } = img;
    const nCols = line.colTop.length;

    for (let x = 0; x < dstW; x++) {
      const u = (x + 0.5) / dstW;
      const fx = x1 + u * sw - 0.5;
      const x0 = Math.max(0, Math.min(W - 1, Math.floor(fx)));
      const x1p = Math.min(W - 1, x0 + 1);
      const wx = Math.max(0, Math.min(1, fx - x0));

      // Interpolate smoothed top & bottom contour at this column
      const cf = u * (nCols - 1);
      const c0 = Math.max(0, Math.min(nCols - 1, Math.floor(cf)));
      const c1 = Math.min(nCols - 1, c0 + 1);
      const wc = cf - c0;
      const topY = line.colTop[c0] * (1 - wc) + line.colTop[c1] * wc;
      const botY = line.colBot[c0] * (1 - wc) + line.colBot[c1] * wc;
      const colH = Math.max(6, botY - topY);

      for (let y = 0; y < dstH; y++) {
        const fy = topY + ((y + 0.5) * colH) / dstH - 0.5;
        const y0 = Math.max(0, Math.min(H - 1, Math.floor(fy)));
        const y1p = Math.min(H - 1, y0 + 1);
        const wy = Math.max(0, Math.min(1, fy - y0));

        const i00 = (y0 * W + x0) * 4;
        const i10 = (y0 * W + x1p) * 4;
        const i01 = (y1p * W + x0) * 4;
        const i11 = (y1p * W + x1p) * 4;

        const w00 = (1 - wx) * (1 - wy);
        const w10 = wx * (1 - wy);
        const w01 = (1 - wx) * wy;
        const w11 = wx * wy;

        const r = (data[i00] * w00 + data[i10] * w10 + data[i01] * w01 + data[i11] * w11) / 255;
        const g = (data[i00 + 1] * w00 + data[i10 + 1] * w10 + data[i01 + 1] * w01 + data[i11 + 1] * w11) / 255;
        const b = (data[i00 + 2] * w00 + data[i10 + 2] * w10 + data[i01 + 2] * w01 + data[i11 + 2] * w11) / 255;

        const idx = y * dstW + x;
        const v = (0.299 * r + 0.587 * g + 0.114 * b - 0.5) / 0.5;  // grey, same as training
        out[idx] = v;
        out[plane + idx] = v;
        out[2 * plane + idx] = v;
      }
    }
    return out;
  }

  /** Run PP-OCRv6 DB Detector and return sorted text lines with wavy/tilted contour profiles */
  private async detectLines(img: RawRGBA): Promise<DetectedLine[]> {
    const ort = require("onnxruntime-react-native");
    const maxSide = 1280;
    const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
    const dw = Math.max(32, Math.round((img.width * scale) / 32) * 32);
    const dh = Math.max(32, Math.round((img.height * scale) / 32) * 32);

    const nchw = this.cropResizeToNCHW(img, 0, 0, img.width, img.height, dw, dh, "det");
    const inputName = this.detSession.inputNames[0];
    const outMap = await this.detSession.run({ [inputName]: new ort.Tensor("float32", nchw, [1, 3, dh, dw]) });
    const probTensor = outMap[this.detSession.outputNames[0]];
    const prob = probTensor.data as Float32Array;
    const mapH = probTensor.dims[2];
    const mapW = probTensor.dims[3];

    const visited = new Uint8Array(mapH * mapW);
    const thresh = 0.25;
    let lines: DetectedLine[] = [];
    const stack = new Int32Array(mapH * mapW);
    const compPts = new Int32Array(mapH * mapW);

    for (let y = 0; y < mapH; y++) {
      for (let x = 0; x < mapW; x++) {
        const start = y * mapW + x;
        if (visited[start] || prob[start] < thresh) continue;
        let top = 0;
        stack[top++] = start;
        visited[start] = 1;
        let minX = x, maxX = x, minY = y, maxY = y, cnt = 0;

        while (top > 0) {
          const p = stack[--top];
          const py = (p / mapW) | 0;
          const px = p - py * mapW;
          compPts[cnt++] = p;
          if (px < minX) minX = px;
          if (px > maxX) maxX = px;
          if (py < minY) minY = py;
          if (py > maxY) maxY = py;

          if (px > 0 && !visited[p - 1] && prob[p - 1] >= thresh) { visited[p - 1] = 1; stack[top++] = p - 1; }
          if (px + 1 < mapW && !visited[p + 1] && prob[p + 1] >= thresh) { visited[p + 1] = 1; stack[top++] = p + 1; }
          if (py > 0 && !visited[p - mapW] && prob[p - mapW] >= thresh) { visited[p - mapW] = 1; stack[top++] = p - mapW; }
          if (py + 1 < mapH && !visited[p + mapW] && prob[p + mapW] >= thresh) { visited[p + mapW] = 1; stack[top++] = p + mapW; }
        }

        if (cnt < 10) continue;
        const sx = img.width / mapW;
        const sy = img.height / mapH;
        const spanW = maxX - minX + 1;
        const bw = spanW * sx;
        const bh = (maxY - minY + 1) * sy;
        if (bw < 8 || bh < 6) continue;

        // least-squares centre line of the component (image coords): its tilt drives the row ordering
        let mx = 0, my = 0;
        for (let k = 0; k < cnt; k++) { const p = compPts[k]; const py = (p / mapW) | 0; mx += p - py * mapW; my += py; }
        mx /= cnt; my /= cnt;
        let vxx = 0, vxy = 0;
        for (let k = 0; k < cnt; k++) {
          const p = compPts[k]; const py = (p / mapW) | 0; const dx = p - py * mapW - mx;
          vxx += dx * dx; vxy += dx * (py - my);
        }
        const slope = spanW >= 4 && vxx > 0 ? (vxy / vxx) * (sy / sx) : 0;
        let textH = bh;

        // Build per-column Y-mid & local height profile to dewarp tilted / curved / wavy lines
        let colTop: Float32Array | undefined;
        let colBot: Float32Array | undefined;
        if (spanW >= 8) {
          const cMin = new Float32Array(spanW).fill(1e9);
          const cMax = new Float32Array(spanW).fill(-1e9);
          for (let k = 0; k < cnt; k++) {
            const p = compPts[k];
            const py = (p / mapW) | 0;
            const px = p - py * mapW - minX;
            if (py < cMin[px]) cMin[px] = py;
            if (py > cMax[px]) cMax[px] = py;
          }
          // Fill any empty columns from nearest valid neighbor
          let lastMin = minY, lastMax = maxY;
          const heights: number[] = [];
          for (let c = 0; c < spanW; c++) {
            if (cMin[c] <= cMax[c]) {
              lastMin = cMin[c];
              lastMax = cMax[c];
              heights.push((cMax[c] - cMin[c] + 1) * sy);
            } else {
              cMin[c] = lastMin;
              cMax[c] = lastMax;
            }
          }
          heights.sort((a, b) => a - b);
          const medH = heights.length ? heights[Math.floor(heights.length * 0.65)] : bh;
          textH = medH;
          // Generous vertical padding so Lao tall stems (ປ ຝ ຟ ໂ ໃ ໄ), stacked top marks, and bottom ຸ ູ ຼ are NEVER clipped
          const padTop = Math.max(8, medH * 0.56);
          const padBot = Math.max(7, medH * 0.48);

          // Moving-average smooth centerline so curve follows wavy/tilted text smoothly
          const win = Math.max(2, Math.min(12, Math.floor(spanW / 8)));
          colTop = new Float32Array(spanW);
          colBot = new Float32Array(spanW);
          let midLo = 1e9, midHi = -1e9;
          for (let c = 0; c < spanW; c++) {
            let sumMid = 0, n = 0;
            const lo = Math.max(0, c - win);
            const hi = Math.min(spanW - 1, c + win);
            for (let j = lo; j <= hi; j++) {
              sumMid += ((cMin[j] + cMax[j] + 1) * 0.5) * sy;
              n++;
            }
            const mid = sumMid / Math.max(1, n);
            if (mid < midLo) midLo = mid;
            if (mid > midHi) midHi = mid;
            colTop[c] = Math.max(0, mid - medH * 0.5 - padTop);
            colBot[c] = Math.min(img.height, mid + medH * 0.5 + padBot);
          }
          // Follow the centre line only when the line really is tilted / curved. On a straight line the
          // per-column profile just wobbles with the letters (ໃ ໂ stems, ່ ້ marks, ຸ ູ) and squeezes them
          // out of the crop (ຊ້າ -> ຊາ); the straight box keeps every mark.
          if (midHi - midLo < 0.35 * medH) { colTop = undefined; colBot = undefined; }
        }

        // the DB map is a shrunk core of the text: first / last letters need ~0.8 line height of margin
        const padX = Math.max(8, bh * 0.8);
        const padTopBox = Math.max(8, bh * 0.56);
        const padBotBox = Math.max(7, bh * 0.48);
        lines.push({
          box: [
            Math.max(0, Math.floor(minX * sx - padX)),
            Math.max(0, Math.floor(minY * sy - padTopBox)),
            Math.min(img.width, Math.ceil((maxX + 1) * sx + padX)),
            Math.min(img.height, Math.ceil((maxY + 1) * sy + padBotBox))
          ],
          core: [minX * sx, minY * sy, (maxX + 1) * sx, (maxY + 1) * sy],
          colTop,
          colBot,
          mid: [(mx + 0.5) * sx, (my + 0.5) * sy, slope, Math.max(4, Math.min(textH, bh))]
        });
      }
    }

    if (!lines.length) return [{ box: [0, 0, img.width, img.height] }];
    lines = this.dropFaintLines(img, this.mergeOrphanMarks(lines));
    // grow every box to the real ink above / below it (tone marks ່ ້, top vowels, ຸ ູ ຼ) - same rule as the
    // web app (_expand_quad_ink_aware) and the Chrome extension (refineBoxesInkAware). Without it the fixed
    // padding cut stacked marks off: ໃຫ້ -> ໃຫ, ທຸກ -> ທກ, and the Gemma checker had no reading with them.
    this.refineLinesInkAware(img, lines);
    // Reading order on a tilted photo: comparing box heights mixed pieces of neighbouring lines into one row
    // (a 4 degree tilt turned 31 lines into 16 "rows", text came out swapped). Measure the page tilt from the
    // long lines, then order and group by each line's centre line projected onto that tilt.
    const mids = lines.map((l) => {
      if (l.mid) return l.mid;
      const c = l.core || l.box;
      return [(c[0] + c[2]) / 2, (c[1] + c[3]) / 2, 0, Math.max(4, c[3] - c[1])] as [number, number, number, number];
    });
    const longs = lines
      .map((l, i) => ({ w: (l.core || l.box)[2] - (l.core || l.box)[0], s: mids[i][2], h: mids[i][3] }))
      .filter((o) => o.w >= 4 * o.h)
      .sort((a, b) => a.s - b.s);
    let skew = 0;
    if (longs.length) {
      const tot = longs.reduce((a, o) => a + o.w, 0);
      let acc = 0;
      for (const o of longs) { acc += o.w; if (acc >= tot / 2) { skew = o.s; break; } }
      skew = Math.max(-0.35, Math.min(0.35, skew));
    }
    const cx0 = img.width / 2;
    const key = lines.map((_, i) => mids[i][1] - skew * (mids[i][0] - cx0));
    const idx = lines.map((_, i) => i).sort((a, b) => key[a] - key[b]);
    const rowsI: number[][] = [];
    for (const i of idx) {
      let placed = false;
      // only the last few rows can hold this line (sorted by projected centre)
      for (let r = rowsI.length - 1; r >= Math.max(0, rowsI.length - 3); r--) {
        const j = rowsI[r][rowsI[r].length - 1];
        const th = Math.min(mids[i][3], mids[j][3]);
        const d = Math.abs(key[i] - key[j]);
        // side-by-side cells (title | document number) may sit a little higher or lower than each other;
        // pieces stacked above one another are never one row
        const ci = lines[i].core || lines[i].box;
        const sideBySide = rowsI[r].every((k) => {
          const ck = lines[k].core || lines[k].box;
          return Math.min(ci[2], ck[2]) - Math.max(ci[0], ck[0]) < 0.2 * Math.min(ci[2] - ci[0], ck[2] - ck[0]);
        });
        if (d < 0.5 * th || (sideBySide && d < 0.95 * Math.max(mids[i][3], mids[j][3]))) { rowsI[r].push(i); placed = true; break; }
      }
      if (!placed) rowsI.push([i]);
    }
    const rows: DetectedLine[][] = rowsI.map((r) => r.map((i) => lines[i]));
    const ordered: DetectedLine[] = [];
    rows.forEach((r, ri) => {
      r.sort((a, b) => a.box[0] - b.box[0]);
      for (const ln of r) ln.row = ri;
      ordered.push(...r);
    });
    return ordered;
  }

  /**
   * Lao/Thai safety net (same rule as the web app and the Chrome extension): a box much shorter than a
   * text line sitting just ABOVE a line (top vowels / tone marks split off) or just BELOW it (ຸ ູ ຼ) is
   * merged into that line instead of being read as its own junk row ("ນ ນ ມມ", "R", "0").
   * Line height = 75th percentile of core heights; skipped when small pieces are the majority.
   */
  private mergeOrphanMarks(lines: DetectedLine[]): DetectedLine[] {
    if (lines.length < 3) return lines;
    const core = (l: DetectedLine) => l.core || l.box;
    const hs = lines.map((l) => core(l)[3] - core(l)[1]);
    const med = [...hs].sort((a, b) => a - b)[Math.floor(hs.length * 0.75)];
    const small = lines.filter((_, i) => hs[i] < 0.62 * med);
    if (!small.length || small.length >= 0.5 * lines.length) return lines;
    const big = lines.filter((_, i) => hs[i] >= 0.62 * med);
    const kept: DetectedLine[] = [];
    for (const m of small) {
      const mc = core(m);
      const mw = Math.max(1, mc[2] - mc[0]);
      let best: DetectedLine | null = null, bestScore = Infinity, bestSide = "";
      for (const L of big) {
        const lc = core(L);
        if (Math.min(mc[2], lc[2]) - Math.max(mc[0], lc[0]) < 0.5 * mw) continue;
        const lh = lc[3] - lc[1];
        let gap: number, side: string;
        if (mc[3] <= lc[1] + 0.35 * lh) { gap = lc[1] - mc[3]; side = "top"; }
        else if (mc[1] >= lc[3] - 0.35 * lh) { gap = mc[1] - lc[3]; side = "bot"; }
        else { gap = 0; side = "in"; }
        const grown = side === "top" ? lc[3] - mc[1] : mc[3] - lc[1];
        if (gap > 0.6 * med || grown > 1.6 * lh) continue;
        const score = Math.max(0, gap) + (side === "bot" ? 0.15 * med : 0);
        if (score < bestScore) { best = L; bestScore = score; bestSide = side; }
      }
      if (!best) { kept.push(m); continue; }
      const bc = core(best);
      const mbox = m.box;
      if (bestSide === "top") best.box[1] = Math.min(best.box[1], mbox[1]);
      if (bestSide === "bot") best.box[3] = Math.max(best.box[3], mbox[3]);
      best.box[0] = Math.min(best.box[0], mbox[0]);
      best.box[2] = Math.max(best.box[2], mbox[2]);
      if (best.core) {
        best.core = [Math.min(bc[0], mc[0]), Math.min(bc[1], bestSide === "top" ? mc[1] : bc[1]),
                     Math.max(bc[2], mc[2]), Math.max(bc[3], bestSide === "bot" ? mc[3] : bc[3])];
      }
      // the dewarp profile would crop the marks off again: fall back to the plain (straight) box
      best.colTop = undefined;
      best.colBot = undefined;
    }
    return [...big, ...kept];
  }

  /**
   * Ink-aware, neighbour-clamped vertical box refinement (port of the Chrome extension's refineBoxesInkAware):
   * 1) the box may grow up / down only to the midpoint between its core and the nearest overlapping line;
   * 2) inside that band it walks from the core over rows that contain ink (gaps up to 0.55 x core height, so a
   *    floating tone mark is reached) and wraps it with a small margin, never less than a safe minimum margin.
   */
  private refineLinesInkAware(img: RawRGBA, lines: DetectedLine[]): void {
    const { width: W, height: H, data } = img;
    const lum = (x: number, y: number) => { const p = (y * W + x) * 4; return 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]; };
    const cores = lines.map((l) => l.core || l.box);
    const out = lines.map((l, i) => {
      const b = l.box, c = cores[i];
      const coreY1 = c[1], coreY2 = c[3];
      const coreH = Math.max(6, coreY2 - coreY1);
      const x1 = Math.max(0, Math.floor(b[0])), x2 = Math.min(W, Math.ceil(b[2]));
      if (x2 - x1 < 6) return null;
      let ceilY = Math.max(0, coreY1 - coreH * 0.95);
      let floorY = Math.min(H, coreY2 + coreH * 0.8);
      for (let j = 0; j < lines.length; j++) {
        if (j === i) continue;
        const o = cores[j], ob = lines[j].box;
        const ovX = Math.min(b[2], ob[2]) - Math.max(b[0], ob[0]);
        if (ovX < 0.2 * Math.min(b[2] - b[0], ob[2] - ob[0])) continue;
        if (o[3] <= coreY1 + 0.15 * coreH) ceilY = Math.max(ceilY, 0.5 * (o[3] + coreY1));
        else if (o[1] >= coreY2 - 0.15 * coreH) floorY = Math.min(floorY, 0.5 * (coreY2 + o[1]));
      }
      const ry1 = Math.max(0, Math.floor(ceilY)), ry2 = Math.min(H, Math.ceil(floorY)), rh = ry2 - ry1;
      if (rh < 6) return null;
      let sum = 0, mn = 255, mx = 0, n = 0;
      const sx = Math.max(1, Math.floor((x2 - x1) / 120)), sy = Math.max(1, Math.floor(rh / 30));
      for (let y = ry1; y < ry2; y += sy) for (let x = x1; x < x2; x += sx) { const v = lum(x, y); sum += v; if (v < mn) mn = v; if (v > mx) mx = v; n++; }
      const light = (n ? sum / n : 240) >= 127;
      const bg = light ? Math.min(255, mx - 4) : Math.max(0, mn + 4);
      const thr = Math.max(20, 0.16 * Math.abs(bg - (light ? mn : mx)));
      const rowInk = new Uint8Array(rh);
      for (let r = 0; r < rh; r++) for (let x = x1; x < x2; x++) if (Math.abs(lum(x, ry1 + r) - bg) > thr) { rowInk[r] = 1; break; }
      const topRel = Math.max(0, Math.min(rh - 1, Math.floor(coreY1 - ry1)));
      const botRel = Math.max(0, Math.min(rh - 1, Math.ceil(coreY2 - ry1)));
      const maxGap = Math.max(5, Math.round(0.55 * coreH));
      let snapTop = topRel, snapBot = botRel, gap = 0;
      for (let r = topRel; r >= 0; r--) { if (rowInk[r]) { snapTop = r; gap = 0; } else if (++gap > maxGap) break; }
      gap = 0;
      for (let r = botRel; r < rh; r++) { if (rowInk[r]) { snapBot = r; gap = 0; } else if (++gap > maxGap) break; }
      const breath = Math.max(3.5, 0.14 * coreH);
      const safeY1 = Math.max(ceilY, coreY1 - coreH * 0.62);
      const safeY2 = Math.min(floorY, coreY2 + coreH * 0.45);
      const y1 = Math.max(ceilY, Math.min(safeY1, ry1 + snapTop - breath));
      const y2 = Math.min(floorY, Math.max(safeY2, ry1 + snapBot + 1 + breath));
      return y2 - y1 >= 6 ? [y1, y2] : null;
    });
    // apply after all lines are measured (a grown box must not change its neighbours' clamps)
    lines.forEach((l, i) => {
      const r = out[i];
      if (!r) return;
      // grow only: the fixed padding already overlaps tight neighbours on purpose, and clamping it to the
      // midpoint between two shrunk DB cores cut the marks of closely spaced lines (A4 scans got worse)
      const dTop = Math.min(0, r[0] - l.box[1]), dBot = Math.max(0, r[1] - l.box[3]);
      if (!dTop && !dBot) return;
      l.box[1] = Math.floor(l.box[1] + dTop);
      l.box[3] = Math.ceil(l.box[3] + dBot);
      if (l.colTop && l.colBot) {
        for (let c = 0; c < l.colTop.length; c++) {
          l.colTop[c] = Math.max(0, Math.min(H - 2, l.colTop[c] + dTop));
          l.colBot[c] = Math.min(H, Math.max(l.colTop[c] + 4, l.colBot[c] + dBot));
        }
      }
    });
  }

  /**
   * Drop show-through from the back of a thin page / scan ghosts (ink far fainter than the page's real
   * text) and boxes far shorter than a line (dotted leaders, underlines). Same rule as the web app.
   */
  private dropFaintLines(img: RawRGBA, lines: DetectedLine[]): DetectedLine[] {
    if (lines.length < 3) return lines;
    const core = (l: DetectedLine) => l.core || l.box;
    const hs = lines.map((l) => core(l)[3] - core(l)[1]).sort((a, b) => a - b);
    const medH = hs[Math.floor(hs.length / 2)];
    let work = lines.filter((l) => core(l)[3] - core(l)[1] >= 0.45 * medH);
    if (work.length < 2) work = lines;
    const { width: W, height: H, data } = img;
    const con = work.map((l) => {
      const c = core(l);
      const x1 = Math.max(0, Math.floor(c[0])), x2 = Math.min(W, Math.ceil(c[2]));
      const y1 = Math.max(0, Math.floor(c[1])), y2 = Math.min(H, Math.ceil(c[3]));
      const hist = new Uint32Array(256);
      let n = 0;
      for (let y = y1; y < y2; y++) {
        for (let x = x1; x < x2; x++) {
          const q = (y * W + x) * 4;
          hist[(0.299 * data[q] + 0.587 * data[q + 1] + 0.114 * data[q + 2]) | 0]++;
          n++;
        }
      }
      if (n < 16) return 255;
      const pct = (f: number) => { let acc = 0; for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= f * n) return v; } return 255; };
      if (pct(0.5) < 110) return 255;
      return pct(0.9) - pct(0.03);
    });
    const ref = [...con].sort((a, b) => a - b)[Math.floor(con.length * 0.75)];
    if (ref < 60) return work;
    const keep = work.filter((_, i) => con[i] >= 0.33 * ref);
    return keep.length ? keep : work;
  }

  /** Join the cells of one row; dotted leaders ("title ....... 278") become one uniform leader. */
  private joinRowCells(texts: string[], gaps: number[], lh: number): string {
    const LEADER = " .......... ";
    const DIGIT = /^[0-9\u0ED0-\u0ED9\u0E50-\u0E59]/;
    const mid = /\s*(?:[.·_]{3,}|…{2,}|[.…]{3,})[.…·_\s]*(?=[0-9\u0ED0-\u0ED9\u0E50-\u0E59])/g;
    let out = "";
    texts.forEach((raw, k) => {
      const t = raw.replace(mid, LEADER);
      if (k === 0) { out = t; return; }
      const wide = gaps[k - 1] > 2.5 * lh;
      const endsLeader = /\s*[.…·_]{2,}[.…·_\s]*$/.test(out);
      const endsDot = /[.…]\s*$/.test(out);
      if (DIGIT.test(t) && (endsLeader || (wide && endsDot))) out = out.replace(/[\s.…·_]+$/, "") + LEADER + t;
      else out += (wide ? "      " : "   ") + t;
    });
    return out;
  }

  /** Plain text of one page: cells of a row on one line, page indentation kept, blank line only at a
   *  real vertical gap (same rules as the web app / Chrome extension paragraph mode). */
  private formatPagePlain(items: { box: [number, number, number, number]; core?: [number, number, number, number]; text: string; row?: number }[]): string {
    if (!items.length) return "";
    const core = (it: { box: [number, number, number, number]; core?: [number, number, number, number] }) => it.core || it.box;
    const hs = items.map((it) => core(it)[3] - core(it)[1]).sort((a, b) => a - b);
    const lh = Math.max(8, hs[Math.floor(hs.length / 2)] || 16);
    const byRow = new Map<number, typeof items>();
    items.forEach((it, i) => {
      const r = it.row ?? i;
      if (!byRow.has(r)) byRow.set(r, []);
      byRow.get(r)!.push(it);
    });
    const rows = [...byRow.entries()].sort((a, b) => a[0] - b[0]).map((e) => e[1].sort((a, b) => core(a)[0] - core(b)[0]));
    const lefts = rows.map((r) => core(r[0])[0]).sort((a, b) => a - b);
    const bodyLeft = lefts[Math.floor(lefts.length * 0.1)] || 0;
    const out: string[] = [];
    let prevY2: number | null = null;
    for (const r of rows) {
      const y1 = Math.min(...r.map((x) => core(x)[1]));
      const y2 = Math.max(...r.map((x) => core(x)[3]));
      const gaps = r.slice(1).map((x, k) => core(x)[0] - core(r[k])[2]);
      const txt = this.joinRowCells(r.map((x) => x.text), gaps, lh);
      const indent = Math.min(12, Math.max(0, Math.round((core(r[0])[0] - bodyLeft) / (lh * 1.6))) * 2);
      if (prevY2 !== null && y1 - prevY2 > lh * 1.6 && out.length && out[out.length - 1] !== "") out.push("");
      out.push(" ".repeat(indent) + txt);
      prevY2 = y2;
    }
    return out.join("\n").replace(/^\n+|\s+$/g, "");
  }

  /** Recognize a single (possibly tilted/wavy) text line with Lao or Thai SVTR ONNX model */
  private async recognizeLine(img: RawRGBA, line: DetectedLine, mode: OcrModelMode): Promise<string> {
    const ort = require("onnxruntime-react-native");
    const [x1, y1, x2, y2] = line.box;
    const sw = Math.max(1, x2 - x1);
    const sh = line.colTop && line.colBot
      ? Math.max(8, line.colBot[Math.floor(line.colBot.length / 2)] - line.colTop[Math.floor(line.colTop.length / 2)])
      : Math.max(1, y2 - y1);
    const dstH = 48;
    const useThai = mode === "thai";
    const sess = useThai ? this.thaiRecSession : this.recSession;
    const chars = useThai ? this.thaiChars : this.chars;
    const inputName = sess.inputNames[0];

    // One read at a given horizontal stretch. Width limit 4096 like Python (was 1280: long lines got squashed).
    const readAt = async (xScale: number) => {
      const w = Math.max(16, Math.min(4096, Math.round(((sw * dstH) / sh) * xScale / 8) * 8));
      const nchw = this.cropDewarpToNCHW(img, line, w, dstH);
      const om = await sess.run({ [inputName]: new ort.Tensor("float32", nchw, [1, 3, dstH, w]) });
      const lt = om[sess.outputNames[0]];
      const pr = lt.data as Float32Array;
      const tT = lt.dims[1];
      const tC = lt.dims[2];
      // mean probability of the greedily emitted characters (softmax applied if the model returns logits)
      let cs = 0, cn = 0, pv = -1;
      for (let t = 0; t < tT; t++) {
        const base = t * tC;
        let bi = 0, bv = -1e9, sum = 0;
        for (let c = 0; c < tC; c++) { const v = pr[base + c]; sum += v; if (v > bv) { bv = v; bi = c; } }
        if (bi !== 0 && bi !== pv) {
          let pc = bv;
          if (!(bv >= 0 && bv <= 1.001 && sum > 0.95 && sum < 1.05)) {
            let se = 0;
            for (let c = 0; c < tC; c++) { const d = pr[base + c] - bv; if (d > -20) se += Math.exp(d); }
            pc = se > 0 ? 1 / se : 1;
          }
          cs += pc; cn++;
        }
        pv = bi;
      }
      return { probs: pr, T: tT, C: tC, conf: cn ? cs / cn : 0 };
    };

    // Width test-time augmentation (same as lao_ocr/layout.py best_width_probs and the Chrome
    // extension): crowded lines (receipts, condensed/decorative fonts) give CTC too few frames per
    // letter, so tone marks, sub-vowels and repeated digits ("100,000") get dropped. An unsure line
    // is re-read stretched 1.25x / 1.45x and the most confident reading wins.
    // Eval (r18, greedy): receipts 9.9% -> 3.4% CER, 343 fonts 7.8% -> 1.8%, real PDFs unchanged.
    let best = await readAt(1.0);
    if (!useThai && best.conf < 0.97 && sh >= 8) {
      for (const s of [1.25, 1.45]) {
        const r = await readAt(s);
        if (r.conf > best.conf) best = r;
      }
    }
    const { probs, T, C } = best;

    let text = "";
    let prev = -1;
    let confSum = 0;
    let confCnt = 0;
    const charConfs: number[] = [];

    for (let t = 0; t < T; t++) {
      let bestIdx = 0;
      let bestVal = -1e9;
      const base = t * C;
      for (let c = 0; c < C; c++) {
        const v = probs[base + c];
        if (v > bestVal) {
          bestVal = v;
          bestIdx = c;
        }
      }
      let charConf = 1;
      if (bestIdx !== 0 && bestIdx !== prev && bestIdx < chars.length) {
        const ch = chars[bestIdx];
        text += ch;
        let rowSum = 0;
        for (let c = 0; c < C; c++) rowSum += probs[base + c];
        if (bestVal >= 0 && bestVal <= 1.001 && rowSum > 0.95 && rowSum < 1.05) {
          charConf = bestVal;
        } else {
          let sumExp = 0;
          for (let c = 0; c < C; c++) {
            const d = probs[base + c] - bestVal;
            if (d > -20) sumExp += Math.exp(d);
          }
          charConf = sumExp > 0 ? 1 / sumExp : 1;
        }
        confSum += charConf;
        confCnt++;
        charConfs.push(charConf);
      }
      prev = bestIdx;
    }

    this.lastConf = confCnt > 0 ? confSum / confCnt : 0;
    this.lastLowConfWords = {};
    // Compute per-word CTC confidence (flag words with avg < 85% or min < 68%)
    let wStart = -1;
    for (let i = 0; i <= text.length; i++) {
      const ch = i < text.length ? text[i] : " ";
      const isSep = /[\s,.;:!?()[\]{}"'\/\\|]/.test(ch);
      if (!isSep && wStart === -1) {
        wStart = i;
      } else if (isSep && wStart !== -1) {
        const word = text.slice(wStart, i).replace(/ໍ\u0eb2/g, "ຳ").trim();
        if (word.length >= 1) {
          let wSum = 0;
          let wMin = 1;
          let wCnt = 0;
          for (let k = wStart; k < i && k < charConfs.length; k++) {
            const p = charConfs[k];
            wSum += p;
            if (p < wMin) wMin = p;
            wCnt++;
          }
          if (wCnt > 0) {
            const wAvg = wSum / wCnt;
            const scorePct = Math.round(Math.min(wAvg, (wAvg + wMin) * 0.5) * 100);
            if (scorePct < 85) {
              const prevPct = this.lastLowConfWords[word];
              if (prevPct === undefined || scorePct < prevPct) {
                this.lastLowConfWords[word] = scorePct;
              }
            }
          }
        }
        wStart = -1;
      }
    }

    if (useThai) return text.trim();
    // Apply 5-gram Lao CharLM CTC Prefix Beam Search for context-accurate tone marks & look-alike letters!
    if (/[\u0E80-\u0EFF]/.test(text) && this.charLM) {
      const sm = new Float32Array(T * C);
      for (let t = 0; t < T; t++) {
        const base = t * C;
        let maxV = -1e9, sumV = 0;
        for (let c = 0; c < C; c++) { const v = probs[base + c]; if (v > maxV) maxV = v; sumV += v; }
        if (maxV <= 1.001 && sumV > 0.95 && sumV < 1.05) {
          for (let c = 0; c < C; c++) sm[base + c] = Math.max(0, probs[base + c]);
        } else {
          let sumE = 0;
          for (let c = 0; c < C; c++) { const e = Math.exp(Math.max(-30, probs[base + c] - maxV)); sm[base + c] = e; sumE += e; }
          const inv = sumE > 0 ? 1 / sumE : 1 / C;
          for (let c = 0; c < C; c++) sm[base + c] *= inv;
        }
      }
      const blockThai = (c: number) => {
        const ch = chars[c] || "";
        if (mode === "lao") return (ch >= "\u0e00" && ch <= "\u0e7f") || /^[A-Za-z]$/.test(ch);
        return ch >= "\u0e00" && ch <= "\u0e7f";
      };
      if (this.nb) {
        const nb = beamDecodeNBest(sm, T, C, chars, this.charLM, blockThai, 6);
        text = nb[0] || text;
        const final = correctLaoLine(text.replace(/ໍ\u0eb2/g, "ຳ").trim());
        this.nb.set(final, [final, ...nb.slice(1).map((x) => x.replace(/ໍ\u0eb2/g, "ຳ").trim())]);
        return final;
      }
      text = beamDecodeCTC(sm, T, C, chars, this.charLM, blockThai, 0.36, 0.72, 8);
    }
    const cleaned = text.replace(/ໍ\u0eb2/g, "ຳ").trim();
    return correctLaoLine(cleaned);
  }

  /** Format detected boxes + text into structured Markdown (headings, tables, bullets, paragraphs) */
  private formatPageMarkdown(items: { box: [number, number, number, number]; text: string }[]): string {
    if (!items.length) return "";
    const heights = items.map((it) => it.box[3] - it.box[1]).sort((a, b) => a - b);
    const lh = Math.max(10, heights[Math.floor(heights.length / 2)] || 20);

    // Group into visual rows
    const sorted = [...items].sort((a, b) => (a.box[1] + a.box[3]) / 2 - (b.box[1] + b.box[3]) / 2);
    const rows: { box: [number, number, number, number]; text: string }[][] = [];
    for (const it of sorted) {
      let placed = false;
      for (const r of rows) {
        const ref = r[r.length - 1].box;
        const ov = Math.min(ref[3], it.box[3]) - Math.max(ref[1], it.box[1]);
        const minH = Math.min(ref[3] - ref[1], it.box[3] - it.box[1]);
        if (ov > 0.42 * minH) {
          r.push(it);
          r.sort((a, b) => a.box[0] - b.box[0]);
          placed = true;
          break;
        }
      }
      if (!placed) rows.push([it]);
    }

    const out: string[] = [];
    let i = 0;
    let prevY2: number | null = null;
    while (i < rows.length) {
      const r = rows[i];
      const y1 = Math.min(...r.map((x) => x.box[1]));
      const y2 = Math.max(...r.map((x) => x.box[3]));
      const rh = y2 - y1;
      if (prevY2 !== null && y1 - prevY2 > lh * 1.3 && out.length && out[out.length - 1] !== "") {
        out.push("");
      }
      // Table detection: >= 2 consecutive multi-column rows
      if (r.length >= 2) {
        let j = i + 1;
        while (j < rows.length && rows[j].length >= 2) j++;
        if (j - i >= 2) {
          const cols = Math.min(8, Math.max(...rows.slice(i, j).map((x) => x.length)));
          const mkRow = (row: typeof r) =>
            "| " + Array.from({ length: cols }, (_, c) => (row[c]?.text || "").replace(/\|/g, "\\|")).join(" | ") + " |";
          out.push(mkRow(rows[i]));
          out.push("| " + Array(cols).fill("---").join(" | ") + " |");
          for (let k = i + 1; k < j; k++) out.push(mkRow(rows[k]));
          out.push("");
          prevY2 = Math.max(...rows[j - 1].map((x) => x.box[3]));
          i = j;
          continue;
        }
      }
      const txt = r.map((x) => x.text).join("   ").trim();
      if (r.length === 1 && txt.length <= 80 && rh >= lh * 1.32) {
        out.push(`## ${txt}`);
      } else if (/^(?:ມາດຕາ|มาตรา|ໝວດ|หมวด|ພາກ|ภาค|ຂໍ້|ข้อ)\s*[\d໐-໙๐-๙]+/.test(txt)) {
        out.push(`**${txt}**`);
      } else if (/^[•·▪►\-–]\s*/.test(txt)) {
        out.push(`- ${txt.replace(/^[•·▪►\-–]\s*/, "")}`);
      } else {
        out.push(txt);
      }
      prevY2 = y2;
      i++;
    }
    return out.join("\n").replace(/\n{3,}/g, "\n\n").trim();
  }

  /** Run complete 100% offline OCR on one or multiple image URIs with per-page rotations */
  async scanImages(
    uris: string[],
    rotations: number | number[] = 0,
    mode: OcrModelMode = "lao",
    outputFormat: OutputFormatMode = "plain",
    useGemma = false
  ): Promise<OcrResult> {
    const t0 = Date.now();
    await this.init();
    if (mode === "thai") await this.ensureThaiModel();
    const withGemma = useGemma && mode !== "thai" && !!this.charLM && !!(await this.ensureGemma());
    let gemmaChanges: number | null = withGemma ? 0 : null;

    const pages: string[] = [];
    let totalLines = 0;
    let confSum = 0;
    let confCnt = 0;
    const lowConfWords: Record<string, number> = {};

    for (let i = 0; i < uris.length; i++) {
      const deg = Array.isArray(rotations) ? (rotations[i] || 0) : rotations;
      const img = await this.decodeUriToRGBA(uris[i], deg);
      const detLines = await this.detectLines(img);
      const items: { box: [number, number, number, number]; core?: [number, number, number, number]; text: string; row?: number }[] = [];
      this.nb = withGemma ? new Map() : null;

      for (const ln of detLines) {
        const txt = await this.recognizeLine(img, ln, mode);
        if (txt && !/^[\.\-_=~*·•\s]+$/.test(txt)) {
          items.push({ box: ln.box, core: ln.core, text: txt, row: ln.row });
          confSum += this.lastConf;
          confCnt++;
          for (const [w, pct] of Object.entries(this.lastLowConfWords)) {
            if (lowConfWords[w] === undefined || pct < lowConfWords[w]) {
              lowConfWords[w] = pct;
            }
          }
        }
      }
      if (this.nb && items.length) {
        try {
          const nbm = this.nb;
          const keys = [...new Set(items.map((it) => it.text))].filter((k) => nbm.has(k));
          const res = await this.gemma.correct(keys.map((k) => nbm.get(k)));
          const fix = new Map<string, string>();
          keys.forEach((k, j) => { if (res.lines[j] !== k) fix.set(k, res.lines[j]); });
          for (const it of items) { const f = fix.get(it.text); if (f) it.text = f; }
          gemmaChanges = (gemmaChanges || 0) + res.changes.length;
        } catch (e: any) {
          console.warn("Gemma word checker failed:", e);
          this.gemmaErr = String(e?.message || e);
        }
      }
      this.nb = null;
      totalLines += items.length;
      const pageText =
        outputFormat === "markdown"
          ? this.formatPageMarkdown(items)
          : this.formatPagePlain(items);
      const pageHeader =
        outputFormat === "markdown"
          ? `# ໜ້າ ${i + 1}/${uris.length}\n\n${pageText}`
          : `===== ໜ້າ ${i + 1}/${uris.length} =====\n${pageText}`;
      pages.push(uris.length > 1 ? pageHeader : pageText);
    }

    return {
      text: pages.join("\n\n"),
      lineCount: totalLines,
      ms: Date.now() - t0,
      avgConf: confCnt > 0 ? Math.round((confSum / confCnt) * 1000) / 10 : 0,
      lowConfWords,
      gemmaChanges
    };
  }
}

export const mobileOcr = new MobileLaoOcrEngine();
