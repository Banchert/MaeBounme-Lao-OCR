import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Alert,
  Image,
  Keyboard,
  KeyboardAvoidingView,
  Linking,
  Modal,
  Platform,
  ScrollView,
  Share,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View
} from "react-native";
import AsyncStorage from "@react-native-async-storage/async-storage";
import * as Clipboard from "expo-clipboard";
import * as FileSystem from "expo-file-system";
import * as Sharing from "expo-sharing";
import { TRANSLATIONS, UiLang } from "../i18n/translations";
import { exportDocx, exportMarkdown, exportTxt } from "../services/exporter";
import {
  findSuspectLaoWords,
  findSyllableSuspects,
  suggestLaoWords,
  SYLLABLE_COLORS,
  SYLLABLE_LABELS,
  SyllableSpan
} from "../services/ocrEngine";
import { DONATE_INFO } from "../services/monetization";
import { TOP_INSET } from "./HomeScreen";

interface Props {
  uiLang: UiLang;
  initialText: string;
  ms: number;
  avgConf: number;
  lineCount: number;
  images: string[];
  rotations: number[];
  lowConfWords?: Record<string, number>;
  onBack: () => void;
}

type CatKey = "main" | "num" | "en";
type ViewTab = "split" | "orig" | "ocr";
interface CatStyle {
  bold: boolean;
  italic: boolean;
}

const FEEDBACK_KEY = "@maebounmee_feedback_v1";

const FONT_OPTIONS: { label: string; value: string | undefined }[] = [
  { label: "Phetsarath OT", value: "PhetsarathOT" },
  { label: "System", value: undefined },
  { label: "Serif", value: "serif" },
  { label: "Mono", value: "monospace" }
];

export default function ResultScreen({
  uiLang,
  initialText,
  ms,
  avgConf,
  lineCount,
  images,
  rotations,
  lowConfWords = {},
  onBack
}: Props) {
  const t = TRANSLATIONS[uiLang];
  const ISSUE_TAGS = [t.fbTag1, t.fbTag2, t.fbTag3, t.fbTag4, t.fbTag5, t.fbTag6];
  const [styleOpen, setStyleOpen] = useState(false);
  const [text, setText] = useState(initialText);
  const [viewTab, setViewTab] = useState<ViewTab>(images.length > 0 ? "split" : "ocr");
  const [pageIdx, setPageIdx] = useState(0);
  const [imgZoom, setImgZoom] = useState(1);

  const [fontSize, setFontSize] = useState(17);
  const [fontIdx, setFontIdx] = useState(0);
  // Read-only scrollable mode by default so mobile keyboard NEVER pops up when scrolling/viewing!
  const [isEditing, setIsEditing] = useState(false);
  const [colorMode, setColorMode] = useState(true);
  const editorRef = useRef<TextInput>(null);
  const [catStyles, setCatStyles] = useState<Record<CatKey, CatStyle>>({
    main: { bold: false, italic: false },
    num: { bold: true, italic: false },
    en: { bold: false, italic: true }
  });
  const [copied, setCopied] = useState(false);

  // Keyboard-style word suggestion state
  const [cursorWord, setCursorWord] = useState<{ word: string; start: number; end: number } | null>(null);
  const [selectedSuspect, setSelectedSuspect] = useState<string | null>(null);
  // a highlighted span from the Lao syllable checker (impossible marks / misspelling / cut word / unknown)
  const [selectedSpan, setSelectedSpan] = useState<SyllableSpan | null>(null);

  const startEditing = () => {
    setIsEditing(true);
    setTimeout(() => editorRef.current?.focus(), 80);
  };

  const stopEditing = () => {
    Keyboard.dismiss();
    setIsEditing(false);
  };

  // Feedback modal state
  const [fbOpen, setFbOpen] = useState(false);
  const [fbTags, setFbTags] = useState<string[]>([]);
  const [fbNote, setFbNote] = useState("");
  const [fbCount, setFbCount] = useState(0);

  useEffect(() => {
    AsyncStorage.getItem(FEEDBACK_KEY)
      .then((raw) => {
        if (raw) setFbCount((JSON.parse(raw) || []).length);
      })
      .catch(() => {});
  }, []);

  const toggleCat = (cat: CatKey, prop: "bold" | "italic") => {
    setCatStyles((prev) => ({
      ...prev,
      [cat]: { ...prev[cat], [prop]: !prev[cat][prop] }
    }));
  };

  const suspects = useMemo(() => findSuspectLaoWords(text, 12), [text]);
  const sylSpans = useMemo(() => findSyllableSuspects(text, true), [text]);
  const sylLabels = SYLLABLE_LABELS[uiLang] || SYLLABLE_LABELS.lo;
  const sylChecks = useMemo(() => sylSpans.filter((s) => s.kind !== "unknown"), [sylSpans]);
  const suspectSet = useMemo(() => new Set(suspects.map((s) => s.word)), [suspects]);

  // Split text into display tokens preserving whitespace/newlines while tagging numbers, English,
  // and low-confidence / suspect words (for orange underline highlighting!)
  const tokens = useMemo(() => {
    const out: { text: string; cat: CatKey; lowConfPct: number | null; isSuspect: boolean }[] = [];
    const raw = out;
    const re = /(\s+)|([0-9໐-໙๐-๙]+(?:[.,:/\-][0-9໐-໙๐-๙]+)*)|([A-Za-z]+(?:['’\-][A-Za-z]+)*)|([^\s0-9໐-໙๐-๙A-Za-z]+)/g;
    let m: RegExpExecArray | null;
    while ((m = re.exec(text)) !== null) {
      const seg = m[0];
      if (m[1]) {
        out.push({ text: seg, cat: "main", lowConfPct: null, isSuspect: false });
      } else if (m[2]) {
        const clean = seg.trim();
        const pct = lowConfWords[clean] ?? null;
        out.push({ text: seg, cat: "num", lowConfPct: pct, isSuspect: pct !== null });
      } else if (m[3]) {
        const clean = seg.trim();
        const pct = lowConfWords[clean] ?? null;
        out.push({ text: seg, cat: "en", lowConfPct: pct, isSuspect: pct !== null });
      } else {
        // Sub-split Lao/punctuation chunk so punctuation doesn't break word matching
        const subRe = /([\u0E80-\u0EFF]+)|([^\u0E80-\u0EFF]+)/g;
        let sm: RegExpExecArray | null;
        while ((sm = subRe.exec(seg)) !== null) {
          const w = sm[0];
          const pct = lowConfWords[w] ?? null;
          const susp = pct !== null || suspectSet.has(w);
          out.push({ text: w, cat: "main", lowConfPct: pct, isSuspect: susp });
        }
      }
    }
    // split tokens at the checker's span boundaries and tag each piece with its span index (-1 = none)
    const hlAt = new Int32Array(text.length).fill(-1);
    sylSpans.forEach((sp, k) => {
      for (let i = sp.start; i < sp.end && i < text.length; i++) hlAt[i] = k;
    });
    const res: { text: string; cat: CatKey; lowConfPct: number | null; isSuspect: boolean; hl: number }[] = [];
    let off = 0;
    for (const tk of raw) {
      let i = 0;
      while (i < tk.text.length) {
        let j = i + 1;
        while (j < tk.text.length && hlAt[off + j] === hlAt[off + i]) j++;
        res.push({ ...tk, text: tk.text.slice(i, j), hl: hlAt[off + i] });
        i = j;
      }
      off += tk.text.length;
    }
    return res;
  }, [text, lowConfWords, suspectSet, sylSpans]);

  const lowConfList = useMemo(() => {
    const merged: { word: string; confPct: number | null }[] = [];
    const seen = new Set<string>();
    for (const [w, pct] of Object.entries(lowConfWords)) {
      if (text.includes(w) && !seen.has(w)) {
        seen.add(w);
        merged.push({ word: w, confPct: pct });
      }
    }
    for (const s of suspects) {
      if (!seen.has(s.word)) {
        seen.add(s.word);
        merged.push({ word: s.word, confPct: lowConfWords[s.word] ?? null });
      }
    }
    return merged.sort((a, b) => (a.confPct ?? 78) - (b.confPct ?? 78));
  }, [text, lowConfWords, suspects]);

  const activeSpan: SyllableSpan | null = selectedSpan || (!cursorWord && !selectedSuspect ? sylChecks[0] || null : null);
  const activeWord = activeSpan
    ? text.slice(activeSpan.start, activeSpan.end)
    : cursorWord?.word || selectedSuspect || (lowConfList[0]?.word ?? "");
  const activeConfPct = activeWord ? (lowConfWords[activeWord] ?? null) : null;
  const activeSuggestions = useMemo(() => {
    if (!activeWord) return [];
    const merged = activeSpan ? [...activeSpan.suggestions] : [];
    for (const w of suggestLaoWords(activeWord, 6)) if (!merged.includes(w)) merged.push(w);
    return merged.slice(0, 6);
  }, [activeWord, activeSpan]);

  const handleSelectionChange = (e: any) => {
    const pos: number = e?.nativeEvent?.selection?.start ?? 0;
    let s = pos;
    let en = pos;
    while (s > 0 && /[\u0E80-\u0EFF]/.test(text[s - 1])) s--;
    while (en < text.length && /[\u0E80-\u0EFF]/.test(text[en])) en++;
    const w = text.slice(s, en);
    if (w.length >= 2 && w.length <= 14) {
      setCursorWord({ word: w, start: s, end: en });
      setSelectedSuspect(null);
      setSelectedSpan(null);
    } else {
      setCursorWord(null);
    }
  };

  const applySuggestion = (replacement: string) => {
    if (activeSpan && text.slice(activeSpan.start, activeSpan.end) === activeWord) {
      setText(text.slice(0, activeSpan.start) + replacement + text.slice(activeSpan.end));
      setSelectedSpan(null);
      return;
    }
    if (cursorWord && text.slice(cursorWord.start, cursorWord.end) === cursorWord.word) {
      const next = text.slice(0, cursorWord.start) + replacement + text.slice(cursorWord.end);
      setText(next);
      setCursorWord({ word: replacement, start: cursorWord.start, end: cursorWord.start + replacement.length });
    } else if (activeWord) {
      const idx = text.indexOf(activeWord);
      if (idx >= 0) {
        setText(text.slice(0, idx) + replacement + text.slice(idx + activeWord.length));
        setSelectedSuspect(null);
      }
    }
  };

  const toggleFbTag = (tag: string) => {
    setFbTags((prev) => (prev.includes(tag) ? prev.filter((x) => x !== tag) : [...prev, tag]));
  };

  const saveFeedbackOffline = async (): Promise<any> => {
    const entry = {
      ts: new Date().toISOString(),
      issues: fbTags.length ? fbTags : [t.fbTag6],
      note: fbNote.trim(),
      avgConf,
      lineCount,
      pages: images.length,
      ocrSnippet: text.slice(0, 600)
    };
    const raw = await AsyncStorage.getItem(FEEDBACK_KEY);
    const list = raw ? JSON.parse(raw) : [];
    list.push(entry);
    await AsyncStorage.setItem(FEEDBACK_KEY, JSON.stringify(list));
    setFbCount(list.length);
    Alert.alert(t.feedbackSavedOk, `${t.fbSavedCount}: ${list.length}`);
    return entry;
  };

  const sendFeedbackWhatsApp = async () => {
    const entry = await saveFeedbackOffline();
    const msg =
      `[MaeBounmee OCR Feedback]\n` +
      `ปัญหา: ${entry.issues.join(", ")}\n` +
      `AI Conf: ${avgConf}% | ${lineCount} แถว\n` +
      (entry.note ? `หมายเหตุ: ${entry.note}\n` : "") +
      `ข้อความบางส่วน:\n${text.slice(0, 260)}`;
    Linking.openURL(`${DONATE_INFO.WHATSAPP_BASE}?text=${encodeURIComponent(msg)}`);
  };

  const exportFeedbackJson = async () => {
    const raw = (await AsyncStorage.getItem(FEEDBACK_KEY)) || "[]";
    const uri = `${FileSystem.cacheDirectory}maebounmee_feedback_${Date.now()}.json`;
    await FileSystem.writeAsStringAsync(uri, raw, { encoding: FileSystem.EncodingType.UTF8 });
    await Sharing.shareAsync(uri, { mimeType: "application/json" });
  };

  const onShare = async () => {
    try {
      await Share.share({ message: text });
    } catch {}
  };

  const onCopy = async () => {
    await Clipboard.setStringAsync(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const sec = Math.max(0.01, ms / 1000);
  const cps = Math.round(text.length / sec);
  const activeFont = FONT_OPTIONS[fontIdx].value;

  const renderOriginalPane = (fullHeight: boolean) => {
    if (!images.length) return null;
    const curUri = images[pageIdx] || images[0];
    const curRot = rotations[pageIdx] || 0;
    return (
      <View style={[styles.origPane, fullHeight ? { flex: 1 } : { height: 220 }]}>
        <View style={styles.origBar}>
          <Text style={styles.origTitle}>
            🖼️ {t.pageLabel || "หน้า"} {pageIdx + 1}/{images.length} ({curRot}°)
          </Text>
          <View style={{ flexDirection: "row", gap: 4 }}>
            {images.length > 1 && (
              <>
                <TouchableOpacity
                  style={styles.miniChip}
                  onPress={() => setPageIdx((p) => (p - 1 + images.length) % images.length)}
                >
                  <Text style={styles.miniChipTxt}>◀</Text>
                </TouchableOpacity>
                <TouchableOpacity
                  style={styles.miniChip}
                  onPress={() => setPageIdx((p) => (p + 1) % images.length)}
                >
                  <Text style={styles.miniChipTxt}>▶</Text>
                </TouchableOpacity>
              </>
            )}
            <TouchableOpacity
              style={styles.miniChip}
              onPress={() => setImgZoom((z) => (z >= 2 ? 1 : +(z + 0.5).toFixed(1)))}
            >
              <Text style={styles.miniChipTxt}>🔍 {imgZoom}x</Text>
            </TouchableOpacity>
          </View>
        </View>
        <ScrollView horizontal contentContainerStyle={{ flexGrow: 1, justifyContent: "center" }}>
          <ScrollView contentContainerStyle={{ flexGrow: 1, justifyContent: "center", alignItems: "center" }}>
            <Image
              source={{ uri: curUri }}
              style={{
                width: Math.round(330 * imgZoom),
                height: Math.round((fullHeight ? 420 : 180) * imgZoom),
                transform: [{ rotate: `${curRot}deg` }]
              }}
              resizeMode="contain"
            />
          </ScrollView>
        </ScrollView>
      </View>
    );
  };

  return (
    <KeyboardAvoidingView
      style={styles.wrap}
      behavior={Platform.OS === "ios" ? "padding" : "height"}
    >
      <View style={styles.header}>
        <TouchableOpacity onPress={onBack}>
          <Text style={styles.back}>{t.backBtn}</Text>
        </TouchableOpacity>
        <Text style={styles.title} numberOfLines={1}>{t.resultTitle}</Text>
        <View style={styles.fontRow}>
          <TouchableOpacity style={styles.fontBtn} onPress={() => setFontSize((s) => Math.max(12, s - 2))}>
            <Text style={styles.fontBtnTxt}>A-</Text>
          </TouchableOpacity>
          <TouchableOpacity style={styles.fontBtn} onPress={() => setFontSize((s) => Math.min(28, s + 2))}>
            <Text style={styles.fontBtnTxt}>A+</Text>
          </TouchableOpacity>
        </View>
      </View>

      {/* 3-Mode Workspace Switcher (Matches Chrome Extension!) */}
      {images.length > 0 && (
        <View style={styles.tabRow}>
          {(
            [
              ["split", t.tabSplit],
              ["orig", t.tabOrig],
              ["ocr", t.tabOcr]
            ] as [ViewTab, string][]
          ).map(([tab, lbl]) => (
            <TouchableOpacity
              key={tab}
              style={[styles.tabBtn, viewTab === tab && styles.tabBtnActive]}
              onPress={() => setViewTab(tab)}
            >
              <Text style={[styles.tabBtnTxt, viewTab === tab && styles.tabBtnTxtActive]} numberOfLines={1}>
                {lbl}
              </Text>
            </TouchableOpacity>
          ))}
        </View>
      )}

      <View style={styles.perfRow}>
        <Text style={styles.perfPill}>⚡ {sec.toFixed(2)}s</Text>
        <Text style={styles.perfPill}>🎯 AI {avgConf}%</Text>
        <Text style={styles.perfPill}>📄 {lineCount} {t.linesUnit}</Text>
        <Text style={[styles.perfPill, lowConfList.length > 0 && { color: "#c2410c" }]}>
          {lowConfList.length > 0 ? `⚠️ ${lowConfList.length} ${t.lowConfCount}` : t.allConfident}
        </Text>
        {sylChecks.length > 0 && <Text style={[styles.perfPill, { color: "#b91c1c" }]}>🔍 {sylChecks.length}</Text>}
      </View>

      {(viewTab === "split" || viewTab === "orig") && renderOriginalPane(viewTab === "orig")}

      {viewTab !== "orig" && (
        <>
          {/* Edit / Read-Only Toggle + Color Proofread + Font Picker */}
          <View style={styles.styleBar}>
            <View style={styles.styleTopRow}>
              <TouchableOpacity
                style={[styles.editToggleBtn, isEditing && styles.editToggleBtnActive]}
                onPress={isEditing ? stopEditing : startEditing}
              >
                <Text style={[styles.editToggleTxt, isEditing && styles.editToggleTxtActive]}>
                  {isEditing ? t.doneBtn : t.editBtn}
                </Text>
              </TouchableOpacity>
              {!isEditing && (
                <TouchableOpacity
                  style={[styles.modePill, colorMode && styles.modePillActive]}
                  onPress={() => setColorMode((v) => !v)}
                >
                  <Text style={[styles.modePillTxt, colorMode && styles.modePillTxtActive]}>
                    {colorMode ? t.colorOn : t.colorOff}
                  </Text>
                </TouchableOpacity>
              )}
              <TouchableOpacity
                style={[styles.modePill, styleOpen && styles.modePillActive, { marginLeft: "auto" }]}
                onPress={() => setStyleOpen((v) => !v)}
              >
                <Text style={[styles.modePillTxt, styleOpen && styles.modePillTxtActive]}>
                  {t.styleBtn} {styleOpen ? "▴" : "▾"}
                </Text>
              </TouchableOpacity>
            </View>
            {styleOpen && (
            <>
            <View style={styles.styleTopRow}>
              <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={{ gap: 5 }}>
                {FONT_OPTIONS.map((f, idx) => (
                  <TouchableOpacity
                    key={f.label}
                    style={[styles.fontChip, fontIdx === idx && styles.fontChipActive]}
                    onPress={() => setFontIdx(idx)}
                  >
                    <Text style={[styles.fontChipTxt, fontIdx === idx && styles.fontChipTxtActive]}>{f.label}</Text>
                  </TouchableOpacity>
                ))}
              </ScrollView>
            </View>
            <View style={styles.catRow}>
              {(
                [
                  ["main", "ລາວ/ไทย", "#0f172a"],
                  ["num", "123", "#c2410c"],
                  ["en", "ABC", "#1d4ed8"]
                ] as [CatKey, string, string][]
              ).map(([cat, lbl, col]) => (
                <View key={cat} style={styles.catGroup}>
                  <Text style={[styles.catLabel, { color: col }]}>{lbl}</Text>
                  <TouchableOpacity
                    style={[styles.fmtBtn, catStyles[cat].bold && styles.fmtBtnActive]}
                    onPress={() => toggleCat(cat, "bold")}
                  >
                    <Text style={[styles.fmtBtnTxt, catStyles[cat].bold && styles.fmtBtnTxtActive]}>B</Text>
                  </TouchableOpacity>
                  <TouchableOpacity
                    style={[styles.fmtBtn, catStyles[cat].italic && styles.fmtBtnActive]}
                    onPress={() => toggleCat(cat, "italic")}
                  >
                    <Text style={[styles.fmtBtnTxt, { fontStyle: "italic" }, catStyles[cat].italic && styles.fmtBtnTxtActive]}>I</Text>
                  </TouchableOpacity>
                </View>
              ))}
            </View>
            </>
            )}
          </View>

          {/* Confidence Alert + Predictive Word Suggestion Bar */}
          {(activeSuggestions.length > 0 || lowConfList.length > 0 || sylChecks.length > 0) && (
            <View style={styles.suggestBar}>
              <Text style={styles.suggestTitle}>
                {activeSpan
                  ? `🔍 ${sylLabels[activeSpan.kind]} 「${activeWord}」`
                  : activeWord
                  ? activeConfPct !== null
                    ? `${t.unsureWord} 「${activeWord}」 (${t.confWord} ${activeConfPct}% • ${t.riskWord} ${100 - activeConfPct}%)`
                    : `${t.suggestBar} 「${activeWord}」`
                  : t.suggestBar}
              </Text>
              <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={{ gap: 6 }}>
                {activeSuggestions.map((s) => (
                  <TouchableOpacity key={s} style={styles.sugChip} onPress={() => applySuggestion(s)}>
                    <Text style={[styles.sugChipTxt, { fontFamily: activeFont }]}>{s}</Text>
                  </TouchableOpacity>
                ))}
                {sylChecks.slice(0, 8).map((sp) => {
                  const col = SYLLABLE_COLORS[sp.kind];
                  const on = !!activeSpan && activeSpan.start === sp.start && activeSpan.end === sp.end;
                  return (
                    <TouchableOpacity
                      key={`syl-${sp.start}`}
                      style={[styles.suspectChip, { backgroundColor: col.bg, borderColor: col.line }, on && { borderWidth: 2 }]}
                      onPress={() => {
                        setCursorWord(null);
                        setSelectedSuspect(null);
                        setSelectedSpan(sp);
                      }}
                    >
                      <Text style={[styles.suspectChipTxt, { color: col.line, fontFamily: activeFont }]}>
                        🔍 {text.slice(sp.start, sp.end)}
                      </Text>
                    </TouchableOpacity>
                  );
                })}
                {lowConfList.slice(0, 8).map((item) => (
                  <TouchableOpacity
                    key={item.word}
                    style={[styles.suspectChip, activeWord === item.word && styles.suspectChipActive]}
                    onPress={() => {
                      setCursorWord(null);
                      setSelectedSpan(null);
                      setSelectedSuspect(item.word);
                    }}
                  >
                    <Text style={styles.suspectChipTxt}>
                      ⚠️ {item.word}{item.confPct !== null ? ` (${100 - item.confPct}%)` : ""}
                    </Text>
                  </TouchableOpacity>
                ))}
              </ScrollView>
            </View>
          )}

          {!isEditing ? (
            <ScrollView
              style={styles.richBox}
              contentContainerStyle={{ padding: 14, paddingBottom: 28 }}
              showsVerticalScrollIndicator={true}
              persistentScrollbar={true}
              nestedScrollEnabled={true}
              keyboardShouldPersistTaps="handled"
            >
              <Text style={{ fontFamily: activeFont, fontSize, lineHeight: Math.round(fontSize * 1.72) }}>
                {tokens.map((tk, i) => {
                  const st = catStyles[tk.cat];
                  const baseColor = colorMode
                    ? tk.cat === "num"
                      ? "#c2410c"
                      : tk.cat === "en"
                        ? "#1d4ed8"
                        : "#0f172a"
                    : "#0f172a";
                  const sp = tk.hl >= 0 ? sylSpans[tk.hl] : null;
                  const sylCol = sp ? SYLLABLE_COLORS[sp.kind] : null;
                  const isFlagged = tk.isSuspect || !!sp;
                  return (
                    <Text
                      key={i}
                      onPress={
                        sp
                          ? () => {
                              setCursorWord(null);
                              setSelectedSuspect(null);
                              setSelectedSpan(sp);
                            }
                          : isFlagged
                          ? () => {
                              setCursorWord(null);
                              setSelectedSpan(null);
                              setSelectedSuspect(tk.text.trim());
                            }
                          : undefined
                      }
                      style={{
                        color: baseColor,
                        fontWeight: st.bold ? "700" : "400",
                        fontStyle: st.italic ? "italic" : "normal",
                        textDecorationLine: isFlagged ? "underline" : "none",
                        textDecorationColor: sylCol ? sylCol.line : isFlagged ? "#f97316" : undefined,
                        backgroundColor: sylCol ? sylCol.bg : isFlagged ? "#fff7ed" : "transparent"
                      }}
                    >
                      {tk.text}
                    </Text>
                  );
                })}
              </Text>
            </ScrollView>
          ) : (
            <TextInput
              ref={editorRef}
              style={[
                styles.editor,
                {
                  fontFamily: activeFont,
                  fontSize,
                  lineHeight: Math.round(fontSize * 1.65),
                  fontWeight: catStyles.main.bold ? "700" : "400",
                  fontStyle: catStyles.main.italic ? "italic" : "normal"
                }
              ]}
              multiline
              scrollEnabled
              value={text}
              onChangeText={setText}
              onSelectionChange={handleSelectionChange}
              textAlignVertical="top"
            />
          )}
        </>
      )}

      <View style={styles.actions}>
        <View style={styles.row}>
          <TouchableOpacity style={[styles.btn, styles.green, { flex: 2 }]} onPress={onCopy}>
            <Text style={styles.btnText}>{copied ? t.copied : t.copyBtn}</Text>
          </TouchableOpacity>
          <TouchableOpacity style={[styles.btn, styles.blue, { flex: 1 }]} onPress={onShare}>
            <Text style={styles.btnText}>{t.shareBtn}</Text>
          </TouchableOpacity>
          <TouchableOpacity style={[styles.btn, styles.amber, { flex: 0.8 }]} onPress={() => setFbOpen(true)}>
            <Text style={styles.btnTextDark} numberOfLines={1}>🐛{fbCount > 0 ? ` ${fbCount}` : ""}</Text>
          </TouchableOpacity>
        </View>
        <View style={styles.row}>
          <TouchableOpacity style={[styles.btn, styles.outline, { flex: 1 }]} onPress={() => exportTxt(text)}>
            <Text style={styles.btnTextDark}>💾 .txt</Text>
          </TouchableOpacity>
          <TouchableOpacity style={[styles.btn, styles.outline, { flex: 1 }]} onPress={() => exportMarkdown(text)}>
            <Text style={styles.btnTextDark}>🧾 .md</Text>
          </TouchableOpacity>
          <TouchableOpacity style={[styles.btn, styles.blue, { flex: 1.2 }]} onPress={() => exportDocx(text)}>
            <Text style={styles.btnText}>📘 .docx</Text>
          </TouchableOpacity>
        </View>
      </View>

      {/* Offline-First User Feedback / Issue Report Modal */}
      <Modal visible={fbOpen} transparent animationType="fade">
        <View style={styles.modalBg}>
          <View style={styles.modal}>
            <Text style={styles.modalTitle}>{t.feedbackTitle}</Text>
            <Text style={styles.modalSub}>{t.feedbackDesc}</Text>
            <View style={styles.tagGrid}>
              {ISSUE_TAGS.map((tag) => {
                const on = fbTags.includes(tag);
                return (
                  <TouchableOpacity
                    key={tag}
                    style={[styles.issueTag, on && styles.issueTagOn]}
                    onPress={() => toggleFbTag(tag)}
                  >
                    <Text style={[styles.issueTagTxt, on && styles.issueTagTxtOn]}>
                      {on ? "✓ " : ""}{tag}
                    </Text>
                  </TouchableOpacity>
                );
              })}
            </View>
            <TextInput
              style={styles.fbInput}
              placeholder={t.fbPlaceholder}
              multiline
              value={fbNote}
              onChangeText={setFbNote}
            />
            <View style={styles.row}>
              <TouchableOpacity style={[styles.btn, styles.blue, { flex: 1 }]} onPress={saveFeedbackOffline}>
                <Text style={styles.btnText}>{t.feedbackSave}</Text>
              </TouchableOpacity>
              <TouchableOpacity style={[styles.btn, styles.green, { flex: 1 }]} onPress={sendFeedbackWhatsApp}>
                <Text style={styles.btnText}>{t.feedbackSend}</Text>
              </TouchableOpacity>
            </View>
            <View style={styles.row}>
              <TouchableOpacity style={[styles.btn, styles.outline, { flex: 1 }]} onPress={exportFeedbackJson}>
                <Text style={styles.btnTextDark}>{t.feedbackExport} ({fbCount})</Text>
              </TouchableOpacity>
              <TouchableOpacity style={[styles.btn, styles.outline, { flex: 1 }]} onPress={() => setFbOpen(false)}>
                <Text style={styles.btnTextDark}>{t.closeBtn}</Text>
              </TouchableOpacity>
            </View>
          </View>
        </View>
      </Modal>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  wrap: { flex: 1, backgroundColor: "#f8fafc" },
  header: { backgroundColor: "#1e3a8a", padding: 12, paddingTop: TOP_INSET + 4, flexDirection: "row", justifyContent: "space-between", alignItems: "center", gap: 6 },
  back: { color: "#bfdbfe", fontSize: 13.5, fontWeight: "700" },
  title: { flex: 1, color: "#fff", fontSize: 13.5, fontWeight: "700", textAlign: "center" },
  fontRow: { flexDirection: "row", gap: 4 },
  fontBtn: { backgroundColor: "rgba(255,255,255,0.22)", paddingHorizontal: 7, paddingVertical: 4, borderRadius: 6 },
  fontBtnTxt: { color: "#fff", fontSize: 11.5, fontWeight: "700" },
  tabRow: { flexDirection: "row", backgroundColor: "#e2e8f0", padding: 4, gap: 4 },
  tabBtn: { flex: 1, paddingVertical: 6, borderRadius: 6, alignItems: "center" },
  tabBtnActive: { backgroundColor: "#fff" },
  tabBtnTxt: { fontSize: 11.5, fontWeight: "700", color: "#475569" },
  tabBtnTxtActive: { color: "#1d4ed8" },
  perfRow: { flexDirection: "row", justifyContent: "space-around", backgroundColor: "#f0fdf4", borderBottomWidth: 1, borderColor: "#dcfce7", paddingVertical: 5 },
  perfPill: { fontSize: 11, fontWeight: "700", color: "#15803d" },
  origPane: { backgroundColor: "#0f172a", borderBottomWidth: 1, borderColor: "#334155" },
  origBar: { flexDirection: "row", justifyContent: "space-between", alignItems: "center", paddingHorizontal: 10, paddingVertical: 5, backgroundColor: "#1e293b" },
  origTitle: { color: "#e2e8f0", fontSize: 11.5, fontWeight: "700" },
  miniChip: { backgroundColor: "#334155", paddingHorizontal: 8, paddingVertical: 3, borderRadius: 5 },
  miniChipTxt: { color: "#fff", fontSize: 11, fontWeight: "700" },
  styleBar: { backgroundColor: "#fff", borderBottomWidth: 1, borderColor: "#e2e8f0", paddingHorizontal: 10, paddingVertical: 6, gap: 5 },
  styleTopRow: { flexDirection: "row", alignItems: "center", gap: 6 },
  editToggleBtn: { borderWidth: 1.5, borderColor: "#2563eb", backgroundColor: "#eff6ff", paddingHorizontal: 10, paddingVertical: 5, borderRadius: 7 },
  editToggleBtnActive: { backgroundColor: "#059669", borderColor: "#059669" },
  editToggleTxt: { fontSize: 11.5, fontWeight: "800", color: "#1d4ed8" },
  editToggleTxtActive: { color: "#ffffff" },
  modePill: { borderWidth: 1, borderColor: "#cbd5e1", backgroundColor: "#f8fafc", paddingHorizontal: 8, paddingVertical: 4, borderRadius: 6 },
  modePillActive: { backgroundColor: "#eff6ff", borderColor: "#2563eb" },
  modePillTxt: { fontSize: 11, fontWeight: "700", color: "#334155" },
  modePillTxtActive: { color: "#1d4ed8" },
  fontChip: { borderWidth: 1, borderColor: "#cbd5e1", backgroundColor: "#f8fafc", paddingHorizontal: 8, paddingVertical: 4, borderRadius: 6 },
  fontChipActive: { backgroundColor: "#1e3a8a", borderColor: "#1e3a8a" },
  fontChipTxt: { fontSize: 11, fontWeight: "600", color: "#334155" },
  fontChipTxtActive: { color: "#fff" },
  catRow: { flexDirection: "row", justifyContent: "space-between", gap: 6 },
  catGroup: { flexDirection: "row", alignItems: "center", gap: 3, backgroundColor: "#f8fafc", borderWidth: 1, borderColor: "#e2e8f0", borderRadius: 6, paddingHorizontal: 6, paddingVertical: 2 },
  catLabel: { fontSize: 10.5, fontWeight: "700", marginRight: 2 },
  fmtBtn: { width: 22, height: 22, borderRadius: 4, borderWidth: 1, borderColor: "#cbd5e1", backgroundColor: "#fff", alignItems: "center", justifyContent: "center" },
  fmtBtnActive: { backgroundColor: "#1d4ed8", borderColor: "#1d4ed8" },
  fmtBtnTxt: { fontSize: 11, fontWeight: "800", color: "#334155" },
  fmtBtnTxtActive: { color: "#fff" },
  suggestBar: { backgroundColor: "#eff6ff", borderBottomWidth: 1, borderColor: "#bfdbfe", paddingHorizontal: 10, paddingVertical: 6, gap: 4 },
  suggestTitle: { fontSize: 11, fontWeight: "700", color: "#1e40af" },
  sugChip: { backgroundColor: "#2563eb", paddingHorizontal: 10, paddingVertical: 5, borderRadius: 999 },
  sugChipTxt: { color: "#fff", fontSize: 13, fontWeight: "700" },
  suspectChip: { backgroundColor: "#fef3c7", borderWidth: 1, borderColor: "#f59e0b", paddingHorizontal: 8, paddingVertical: 4, borderRadius: 999 },
  suspectChipActive: { backgroundColor: "#fde68a", borderColor: "#b45309" },
  suspectChipTxt: { color: "#92400e", fontSize: 11.5, fontWeight: "700" },
  richBox: { flex: 1, margin: 10, backgroundColor: "#fff", borderRadius: 10, borderWidth: 1, borderColor: "#93c5fd" },
  editor: { flex: 1, margin: 10, padding: 12, backgroundColor: "#fff", borderRadius: 10, borderWidth: 1, borderColor: "#cbd5e1", color: "#0f172a" },
  actions: { padding: 10, paddingBottom: Platform.OS === "ios" ? 30 : 16, gap: 8, backgroundColor: "#fff", borderTopWidth: 1, borderColor: "#e2e8f0" },
  row: { flexDirection: "row", gap: 8 },
  btn: { padding: 11, borderRadius: 9, alignItems: "center" },
  green: { backgroundColor: "#059669" },
  blue: { backgroundColor: "#2563eb" },
  amber: { backgroundColor: "#fef3c7", borderWidth: 1, borderColor: "#f59e0b" },
  outline: { backgroundColor: "#fff", borderWidth: 1, borderColor: "#cbd5e1" },
  btnText: { color: "#fff", fontWeight: "700", fontSize: 13 },
  btnTextDark: { color: "#0f172a", fontWeight: "700", fontSize: 13 },
  modalBg: { flex: 1, backgroundColor: "rgba(15,23,42,0.55)", justifyContent: "center", padding: 18 },
  modal: { backgroundColor: "#fff", borderRadius: 14, padding: 16, gap: 10 },
  modalTitle: { fontSize: 16, fontWeight: "700", color: "#1e3a8a" },
  modalSub: { fontSize: 12.5, color: "#475569" },
  tagGrid: { flexDirection: "row", flexWrap: "wrap", gap: 6 },
  issueTag: { borderWidth: 1, borderColor: "#cbd5e1", borderRadius: 999, paddingHorizontal: 10, paddingVertical: 6, backgroundColor: "#f8fafc" },
  issueTagOn: { backgroundColor: "#dbeafe", borderColor: "#2563eb" },
  issueTagTxt: { fontSize: 12, color: "#334155", fontWeight: "600" },
  issueTagTxtOn: { color: "#1d4ed8", fontWeight: "700" },
  fbInput: { borderWidth: 1, borderColor: "#cbd5e1", borderRadius: 8, padding: 10, minHeight: 72, textAlignVertical: "top", fontSize: 13 }
});
