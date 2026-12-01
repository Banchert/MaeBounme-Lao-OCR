import React, { useState } from "react";
import {
  Alert,
  Image,
  Linking,
  Modal,
  Platform,
  ScrollView,
  StatusBar,
  StyleSheet,
  Text,
  TouchableOpacity,
  View
} from "react-native";
import * as ImagePicker from "expo-image-picker";
import { TRANSLATIONS, UiLang } from "../i18n/translations";
import { mobileOcr, OcrModelMode, OutputFormatMode, GEMMA_AVAILABLE } from "../services/ocrEngine";
import { DONATE_INFO } from "../services/monetization";

interface Props {
  uiLang: UiLang;
  setUiLang: (l: UiLang) => void;
  onResult: (
    text: string,
    ms: number,
    avgConf: number,
    lineCount: number,
    images: string[],
    rotations: number[],
    lowConfWords: Record<string, number>
  ) => void;
}

/** Space for the status bar / iPhone notch (no extra dependency needed). */
export const TOP_INSET = Platform.OS === "ios" ? 50 : (StatusBar.currentHeight || 24) + 6;
const SHOW_DONATE = Platform.OS !== "ios" || DONATE_INFO.SHOW_DONATE_ON_IOS;

export default function HomeScreen({ uiLang, setUiLang, onResult }: Props) {
  const t = TRANSLATIONS[uiLang];
  const [images, setImages] = useState<string[]>([]);
  const [rotations, setRotations] = useState<number[]>([]);
  const [activeIdx, setActiveIdx] = useState(0);
  const [modelMode, setModelMode] = useState<OcrModelMode>("lao");
  const [outputFormat, setOutputFormat] = useState<OutputFormatMode>("plain");
  const [gemmaMode, setGemmaMode] = useState<"off" | "on">("off");
  const [busy, setBusy] = useState(false);
  const [donateOpen, setDonateOpen] = useState(false);
  const [activeQr, setActiveQr] = useState<"lak" | "usd" | "thb" | null>(null);

  const QR_IMAGES = {
    lak: require("../../assets/images/qr_lak.jpg"),
    usd: require("../../assets/images/qr_usd.jpg"),
    thb: require("../../assets/images/qr_thb.jpg")
  };

  /** New photos are ADDED after the existing pages (multi-page documents by camera or gallery). */
  const appendPages = (uris: string[]) => {
    if (!uris.length) return;
    setImages((prev) => {
      setActiveIdx(prev.length);
      return [...prev, ...uris];
    });
    setRotations((prev) => [...prev, ...uris.map(() => 0)]);
  };

  const pickCamera = async () => {
    const perm = await ImagePicker.requestCameraPermissionsAsync();
    if (!perm.granted) return;
    // allowsEditing is OFF: on iOS it forces a SQUARE crop, which cuts A4 pages.
    const res = await ImagePicker.launchCameraAsync({ quality: 0.95, allowsEditing: false });
    if (!res.canceled && res.assets[0]) appendPages([res.assets[0].uri]);
  };

  const pickGallery = async () => {
    const res = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ImagePicker.MediaTypeOptions.Images,
      allowsMultipleSelection: true,
      quality: 0.95
    });
    if (!res.canceled && res.assets.length) appendPages(res.assets.map((a) => a.uri));
  };

  const rotateCurrent = () => {
    setRotations((prev) => prev.map((r, idx) => (idx === activeIdx ? (r + 90) % 360 : r)));
  };

  const rotateAll = () => {
    setRotations((prev) => prev.map((r) => (r + 90) % 360));
  };

  const removeCurrentPage = () => {
    setImages((prev) => prev.filter((_, idx) => idx !== activeIdx));
    setRotations((prev) => prev.filter((_, idx) => idx !== activeIdx));
    setActiveIdx((idx) => Math.max(0, idx - 1));
  };

  const clearAll = () => {
    setImages([]);
    setRotations([]);
    setActiveIdx(0);
  };

  const onScanPress = async () => {
    if (!images.length || busy) return;
    setBusy(true);
    try {
      const res = await mobileOcr.scanImages(images, rotations, modelMode, outputFormat, GEMMA_AVAILABLE && gemmaMode === "on");
      onResult(res.text, res.ms, res.avgConf, res.lineCount, images, rotations, res.lowConfWords || {});
    } catch (e: any) {
      Alert.alert("OCR Error", e?.message || "Scan failed");
    } finally {
      setBusy(false);
    }
  };

  const Seg = <T extends string>({ items, value, onChange }: { items: [T, string][]; value: T; onChange: (v: T) => void }) => (
    <View style={styles.seg}>
      {items.map(([val, lbl]) => (
        <TouchableOpacity key={val} style={[styles.segBtn, value === val && styles.segBtnActive]} onPress={() => onChange(val)}>
          <Text style={[styles.segTxt, value === val && styles.segTxtActive]} numberOfLines={1}>{lbl}</Text>
        </TouchableOpacity>
      ))}
    </View>
  );

  return (
    <View style={styles.screen}>
      <ScrollView contentContainerStyle={styles.wrap}>
        {/* Header: name + UI language + small donate link */}
        <View style={styles.header}>
          <View style={{ flex: 1 }}>
            <Text style={styles.title}>{t.appName}</Text>
            <Text style={styles.sub}>{t.tagline}</Text>
          </View>
          <View style={{ alignItems: "flex-end", gap: 6 }}>
            <View style={styles.langRow}>
              {(["lo", "th", "en"] as UiLang[]).map((l) => (
                <TouchableOpacity key={l} style={[styles.pill, uiLang === l && styles.pillActive]} onPress={() => setUiLang(l)}>
                  <Text style={[styles.pillText, uiLang === l && styles.pillTextActive]}>
                    {l === "lo" ? "ລາວ" : l === "th" ? "ไทย" : "EN"}
                  </Text>
                </TouchableOpacity>
              ))}
            </View>
            {SHOW_DONATE && (
              <TouchableOpacity onPress={() => setDonateOpen(true)}>
                <Text style={styles.donateLink}>{t.donateBtn}</Text>
              </TouchableOpacity>
            )}
          </View>
        </View>

        {/* Step 1: add pages */}
        <View style={styles.card}>
          <View style={styles.rowGap}>
            <TouchableOpacity style={[styles.bigBtn, styles.primary]} onPress={pickCamera}>
              <Text style={styles.bigIcon}>📷</Text>
              <Text style={styles.btnText}>{t.cameraBtn.replace(/^📷\s*/, "")}</Text>
            </TouchableOpacity>
            <TouchableOpacity style={[styles.bigBtn, styles.secondary]} onPress={pickGallery}>
              <Text style={styles.bigIcon}>🖼️</Text>
              <Text style={styles.btnTextDark}>{t.galleryBtn.replace(/^🖼️\s*/, "")}</Text>
            </TouchableOpacity>
          </View>
          <Text style={styles.hint}>{images.length ? t.addPageHint : t.emptyHint}</Text>
        </View>

        {/* Step 2: check pages */}
        {images.length > 0 && (
          <View style={styles.previewCard}>
            <View style={styles.previewHeader}>
              <Text style={styles.pageBadge}>
                📄 {t.pageLabel} {activeIdx + 1} / {images.length}
                {rotations[activeIdx] ? ` • ${rotations[activeIdx]}°` : ""}
              </Text>
              <View style={{ flexDirection: "row", gap: 6 }}>
                <TouchableOpacity style={styles.removeMiniBtn} onPress={removeCurrentPage}>
                  <Text style={styles.removeMiniText}>{t.removePageBtn}</Text>
                </TouchableOpacity>
                {images.length > 1 && (
                  <TouchableOpacity style={styles.removeMiniBtn} onPress={clearAll}>
                    <Text style={styles.removeMiniText}>{t.clearAllBtn}</Text>
                  </TouchableOpacity>
                )}
              </View>
            </View>

            <Image
              source={{ uri: images[activeIdx] || images[0] }}
              style={[styles.preview, { transform: [{ rotate: `${rotations[activeIdx] || 0}deg` }] }]}
              resizeMode="contain"
            />

            {images.length > 1 && (
              <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.thumbStrip}>
                {images.map((uri, idx) => (
                  <TouchableOpacity
                    key={`${uri}-${idx}`}
                    style={[styles.thumbWrap, idx === activeIdx && styles.thumbActive]}
                    onPress={() => setActiveIdx(idx)}
                  >
                    <Image
                      source={{ uri }}
                      style={[styles.thumbImg, { transform: [{ rotate: `${rotations[idx] || 0}deg` }] }]}
                      resizeMode="cover"
                    />
                    <Text style={[styles.thumbNum, idx === activeIdx && styles.thumbNumActive]}>{idx + 1}</Text>
                  </TouchableOpacity>
                ))}
              </ScrollView>
            )}

            <View style={styles.rowGap}>
              <TouchableOpacity style={styles.toolBtn} onPress={rotateCurrent}>
                <Text style={styles.toolBtnText}>{t.rotateBtn}</Text>
              </TouchableOpacity>
              {images.length > 1 && (
                <TouchableOpacity style={styles.toolBtn} onPress={rotateAll}>
                  <Text style={styles.toolBtnText}>{t.rotateAllBtn}</Text>
                </TouchableOpacity>
              )}
            </View>
          </View>
        )}

        {/* Step 3: options (language of the document, output format) */}
        <View style={styles.settingsCard}>
          <Text style={styles.settingsTitle}>{t.settingsTitle}</Text>
          <Seg<OcrModelMode>
            items={[["lao", t.modeLao], ["lao+en", t.modeLaoEn], ["thai", t.modeThai]]}
            value={modelMode}
            onChange={setModelMode}
          />
          <Seg<OutputFormatMode>
            items={[["plain", t.fmtPlain], ["markdown", t.fmtMd]]}
            value={outputFormat}
            onChange={setOutputFormat}
          />
          {GEMMA_AVAILABLE && <Seg<"off" | "on">
            items={[["off", t.gemmaOff], ["on", t.gemmaOn]]}
            value={gemmaMode}
            onChange={setGemmaMode}
          />}
          {GEMMA_AVAILABLE && gemmaMode === "on" && <Text style={styles.footNote}>{t.gemmaHint}</Text>}
        </View>

        <Text style={styles.footNote}>{t.freeBanner}</Text>
      </ScrollView>

      {/* Sticky scan button: always reachable with one thumb */}
      {images.length > 0 && (
        <View style={styles.stickyBar}>
          <TouchableOpacity style={[styles.scanBtn, busy && { opacity: 0.7 }]} onPress={onScanPress} disabled={busy}>
            <Text style={styles.scanTxt}>{busy ? t.scanning : `${t.scanNowBtn} (${images.length})`}</Text>
          </TouchableOpacity>
        </View>
      )}

      {/* Voluntary donate modal (hidden in the iOS build, see monetization.ts) */}
      <Modal visible={donateOpen} transparent animationType="fade">
        <View style={styles.modalBg}>
          <View style={styles.modal}>
            <Text style={styles.modalTitle}>{t.donateTitle}</Text>
            <View style={styles.dedicationBox}>
              <Text style={styles.dedicationText}>{t.dedication}</Text>
            </View>
            <Text style={styles.modalBody}>{t.donateDesc}</Text>
            <View style={styles.contactBox}>
              <Text style={styles.contactLine}>👤 {DONATE_INFO.DEVELOPER_NAME}</Text>
              <Text style={styles.contactLine}>📘 Facebook: {DONATE_INFO.FACEBOOK_NAME}</Text>
              <Text style={styles.contactLine}>📱 WhatsApp: {DONATE_INFO.WHATSAPP_DISPLAY}</Text>
            </View>
            <View style={styles.rowGap}>
              {(
                [
                  ["lak", "📱 QR ກີບ"],
                  ["usd", "💵 QR USD"],
                  ["thb", "🇹🇭 QR ບາດ"]
                ] as ["lak" | "usd" | "thb", string][]
              ).map(([k, lbl]) => (
                <TouchableOpacity
                  key={k}
                  style={[styles.qrBtn, activeQr === k && styles.qrBtnActive]}
                  onPress={() => setActiveQr((prev) => (prev === k ? null : k))}
                >
                  <Text style={[styles.qrBtnTxt, activeQr === k && styles.qrBtnTxtActive]}>{lbl}</Text>
                </TouchableOpacity>
              ))}
            </View>
            {activeQr && (
              <View style={styles.qrPreviewBox}>
                <Image source={QR_IMAGES[activeQr]} style={styles.qrImg} resizeMode="contain" />
              </View>
            )}
            <TouchableOpacity style={[styles.actionBtn, styles.whatsapp]} onPress={() => Linking.openURL(DONATE_INFO.WHATSAPP_URL)}>
              <Text style={styles.btnText}>💬 WhatsApp: {DONATE_INFO.WHATSAPP_DISPLAY}</Text>
            </TouchableOpacity>
            <TouchableOpacity style={[styles.actionBtn, styles.secondary]} onPress={() => { setActiveQr(null); setDonateOpen(false); }}>
              <Text style={styles.btnTextDark}>{t.closeBtn}</Text>
            </TouchableOpacity>
          </View>
        </View>
      </Modal>
    </View>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: "#f1f5f9" },
  wrap: { flexGrow: 1, paddingBottom: 110 },
  header: { backgroundColor: "#1e3a8a", paddingHorizontal: 16, paddingBottom: 16, paddingTop: TOP_INSET + 8, flexDirection: "row", justifyContent: "space-between", alignItems: "center", gap: 8 },
  title: { color: "#fff", fontSize: 20, fontWeight: "700" },
  sub: { color: "#bfdbfe", fontSize: 12, marginTop: 2 },
  langRow: { flexDirection: "row", backgroundColor: "rgba(255,255,255,0.2)", borderRadius: 8, padding: 2 },
  pill: { paddingHorizontal: 9, paddingVertical: 5, borderRadius: 6 },
  pillActive: { backgroundColor: "#fff" },
  pillText: { color: "#fff", fontSize: 12, fontWeight: "700" },
  pillTextActive: { color: "#1e3a8a" },
  donateLink: { color: "#fde68a", fontSize: 12, fontWeight: "700" },
  card: { margin: 16, marginBottom: 0, gap: 8 },
  rowGap: { flexDirection: "row", gap: 10 },
  bigBtn: { flex: 1, paddingVertical: 18, borderRadius: 14, alignItems: "center", gap: 4 },
  bigIcon: { fontSize: 28 },
  hint: { fontSize: 12, color: "#64748b", textAlign: "center" },
  actionBtn: { padding: 14, borderRadius: 10, alignItems: "center" },
  primary: { backgroundColor: "#2563eb" },
  secondary: { backgroundColor: "#e2e8f0" },
  whatsapp: { backgroundColor: "#16a34a" },
  btnText: { color: "#fff", fontWeight: "700", fontSize: 15, textAlign: "center" },
  btnTextDark: { color: "#0f172a", fontWeight: "700", fontSize: 15, textAlign: "center" },
  previewCard: { margin: 16, marginBottom: 0, backgroundColor: "#fff", borderRadius: 14, padding: 12, borderWidth: 1, borderColor: "#e2e8f0", gap: 10 },
  previewHeader: { flexDirection: "row", justifyContent: "space-between", alignItems: "center", gap: 6 },
  pageBadge: { fontSize: 13, fontWeight: "700", color: "#1e3a8a", flexShrink: 1 },
  removeMiniBtn: { backgroundColor: "#fee2e2", paddingHorizontal: 8, paddingVertical: 5, borderRadius: 6 },
  removeMiniText: { fontSize: 11.5, fontWeight: "700", color: "#b91c1c" },
  preview: { width: "100%", height: 280, borderRadius: 8, backgroundColor: "#f1f5f9" },
  thumbStrip: { flexDirection: "row", gap: 8, paddingVertical: 2 },
  thumbWrap: { width: 60, alignItems: "center", borderRadius: 8, borderWidth: 2, borderColor: "#e2e8f0", padding: 3, backgroundColor: "#f8fafc" },
  thumbActive: { borderColor: "#2563eb", backgroundColor: "#eff6ff" },
  thumbImg: { width: 50, height: 50, borderRadius: 5, backgroundColor: "#e2e8f0" },
  thumbNum: { fontSize: 10.5, fontWeight: "700", color: "#475569", marginTop: 2 },
  thumbNumActive: { color: "#1d4ed8" },
  toolBtn: { flex: 1, padding: 11, borderRadius: 8, backgroundColor: "#f1f5f9", borderWidth: 1, borderColor: "#e2e8f0", alignItems: "center" },
  toolBtnText: { color: "#0f172a", fontWeight: "700", fontSize: 13.5 },
  settingsCard: { margin: 16, marginBottom: 0, backgroundColor: "#fff", borderRadius: 14, padding: 12, borderWidth: 1, borderColor: "#e2e8f0", gap: 8 },
  settingsTitle: { fontSize: 13, fontWeight: "700", color: "#334155" },
  seg: { flexDirection: "row", backgroundColor: "#f1f5f9", borderRadius: 10, padding: 3, gap: 3 },
  segBtn: { flex: 1, paddingVertical: 9, borderRadius: 8, alignItems: "center" },
  segBtnActive: { backgroundColor: "#1d4ed8" },
  segTxt: { fontSize: 12.5, fontWeight: "700", color: "#334155" },
  segTxtActive: { color: "#fff" },
  footNote: { fontSize: 11, color: "#94a3b8", textAlign: "center", marginTop: 16, marginHorizontal: 16 },
  stickyBar: { position: "absolute", left: 0, right: 0, bottom: 0, padding: 12, paddingBottom: Platform.OS === "ios" ? 30 : 14, backgroundColor: "rgba(241,245,249,0.96)", borderTopWidth: 1, borderColor: "#e2e8f0" },
  scanBtn: { backgroundColor: "#2563eb", borderRadius: 14, paddingVertical: 16, alignItems: "center" },
  scanTxt: { color: "#fff", fontSize: 16.5, fontWeight: "800" },
  modalBg: { flex: 1, backgroundColor: "rgba(15,23,42,0.55)", justifyContent: "center", padding: 20 },
  modal: { backgroundColor: "#fff", borderRadius: 14, padding: 18, gap: 10 },
  modalTitle: { fontSize: 17, fontWeight: "700", color: "#1e3a8a" },
  dedicationBox: { backgroundColor: "#fffbeb", borderWidth: 1, borderColor: "#fde68a", borderRadius: 8, padding: 10 },
  dedicationText: { fontSize: 12.5, color: "#78350f", lineHeight: 18 },
  modalBody: { fontSize: 13, color: "#475569", lineHeight: 19 },
  contactBox: { backgroundColor: "#f1f5f9", borderRadius: 8, padding: 10, gap: 4 },
  contactLine: { fontSize: 12.5, color: "#0f172a", fontWeight: "600" },
  qrBtn: { flex: 1, paddingVertical: 8, paddingHorizontal: 4, borderRadius: 8, backgroundColor: "#e2e8f0", alignItems: "center" },
  qrBtnActive: { backgroundColor: "#1d4ed8" },
  qrBtnTxt: { fontSize: 11, fontWeight: "700", color: "#0f172a" },
  qrBtnTxtActive: { color: "#fff" },
  qrPreviewBox: { backgroundColor: "#fff", borderRadius: 10, borderWidth: 1, borderColor: "#cbd5e1", padding: 8, alignItems: "center" },
  qrImg: { width: 220, height: 260 }
});
