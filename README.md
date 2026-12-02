<p align="center">
  <img src="assets/logo.png" alt="MaeBounme Lao-OCR" width="220" />
</p>

<h1 align="center">MaeBounme (Lao • Thai • EN OCR)</h1>

<p align="center">
  <b>100% Free, Lightweight &amp; Truly Offline AI OCR for Lao, Thai, and English</b><br/>
  <i>Apache-2.0 Open-Source — Dedicated in loving memory of Mae Bounme (ອຸທິດແດ່ ແມ່ບຸນມີ)</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0" />
  <img src="https://img.shields.io/badge/Offline-100%25%20Private-green.svg" alt="100% Offline" />
  <img src="https://img.shields.io/badge/Lao%20%7C%20Thai%20%7C%20EN-ONNX%20FP32-orange.svg" alt="ONNX FP32" />
</p>

---

## ✨ Key Features

- **🔒 100% Offline & Private** — Runs completely on your device (Android / Chrome / Desktop). Your photos and confidential documents are **never** uploaded to any cloud server.
- **⚡ Lightweight & Fast** — Compact ONNX models (`~11.8 MB` per language) with high accuracy across Lao, Thai, and English text.
- **📄 Photos & Multi-Page PDFs** — Scan single or multi-page images and PDFs with page-range selection and per-page 90° rotation.
- **📐 Smart Page & Row Rectification** — Auto perspective dewarp (4-corner), 90° orientation fix, wide-angle deskew (±25°), and per-row curved baseline straightening before OCR.
- **🧾 Single-Pass Unified OCR (Text + Markdown Tables + Bill Auto-Checker)** — One model outputs Plain Text, structured Markdown tables (`.md`), and automatic receipt/bill math verification (`qty × price` & Grand Total check).
- **🎯 Per-Word Confidence Highlights & Mobile UX** — Low-confidence words (`<85%`) are automatically underlined in orange with error-risk %, and mobile results open in a smooth read-only scroll view (keyboard only opens when tapping Edit).
- **💡 Built-in Lao Lexicon & Word Suggestions** — Offline Lao vocabulary post-correction and tap-to-fix word suggestions.
- **📑 Side-by-Side Comparison & Export** — Compare original document alongside OCR output, color-coded proofreading, 1-tap copy, and free `.txt` / `.md` / Word (`.docx`) export.
- **🕊️ Free Forever** — Zero ads, zero subscriptions, zero page limits.
- **🐣 Optional Gemma AI Word Checker (Web App, Chrome Extension, Android/iOS app — new)** — An on/off choice next to the Scan button. When on, our own small Lao-trained Gemma model (133 MB, runs offline on the device's CPU, no GPU needed) picks the right word among the OCR's own alternatives (it can never invent text) and only changes a word when it is sure enough (≥ 95% in the web app and Chrome extension, ≥ 90% in the Android app).

### 🆕 What's new (December 2026)
- **Android app v1.10.2** — correct reading order on tilted photos: the app measures the page tilt and groups lines along it. Before, a photo tilted by 2–4° mixed pieces of neighbouring lines into one row (lines came out swapped). Tilted test pages: character error 2° 31.9% → 16.9%, 4° 41.8% → 30.6%; straight pages unchanged.
- **Android app v1.10.1** — keeps tone marks and upper/lower vowels (ໃຫ້, ທຸກ, ວ່າ, ຕ້ອງ were read as ໃຫ, ທກ, ວາ, ຕອງ): each text line's box now grows to the real ink above and below it, the same rule as the web app and the Chrome extension. On 30 test A4 pages: character error 9.47% → 8.70%, mark errors 4.70% → 2.47%. The Gemma checker in the app now changes a word at ≥ 90% sure (was 95%), so it fixes more words.
- **Lao Round 20 recognizer** (web app, Chrome extension v1.7.0, Android app v1.10.2, `models/rec.onnx`): trained on full document pages with all 343 Lao fonts. Accuracy per character: Lao books 99.99% • government PDFs 99.94% • real documents 99.4% • special terms 99.0% • unseen fonts 95.2%.
- **Gemma word checker in every app** ("🐣 Gemma" switch, off by default): a small Gemma 3 270M model we trained for this one job (distilled from a larger Gemma used only during training), vocabulary cut to the 24,749 tokens Lao OCR needs, int8 ONNX (133 MB, `chrome-extension/models/lao_gemma_small/`, stored as 2 parts because of GitHub's 100 MB file limit). Runs fully offline on CPU in the web app, the Chrome extension (WASM, ~0.25 s per checked line) and the mobile app. It changes a word only when ≥ 95% sure (held-out: 24–30% of fixable errors fixed, 0.7% of correct words changed), so on clean pages it usually changes nothing.
  - Shared JS code: `chrome-extension/lao_gemma_small.js` (= `mobile-app/src/services/laoGemmaSmall.js`); Python: `webapp/lao_ocr/llm_correct.py` `SmallCorrector`, export script `webapp/lao_ocr/llm_export.py`.
  - Building the Android app from source: `npm install` joins the model into `mobile-app/assets/models/gemma_small.onnx` (`scripts/join-gemma-model.js`).
  - Two mobile builds from one code base: `eas build --profile preview` (with Gemma) and `eas build --profile preview-lite` (light, `APP_VARIANT=lite` makes `metro.config.js` leave the model out and hide the switch).

---

## 📦 Downloads (Releases)

Check the **[Releases](https://github.com/Banchert/MaeBounme-Lao-OCR/releases)** page to download ready-to-use packages:
- **Android App (`.apk`)** — two versions of the same app (installing one replaces the other):
  - `MaeBounme-Lao-OCR-v1.10.2-lite.apk` — **light**: OCR only, small download (Lao R20 + Thai R3 All-1,256-Fonts 99.5% + OpenThai 2.2 Detector + Lao syllable checker + Confidence Underlines)
  - `MaeBounme-Lao-OCR-v1.10.2-gemma.apk` — **with Gemma**: the same + the 🐣 Gemma word checker (+133 MB, offline)
- **Chrome Side Panel Extension (`.zip`)**: `MaeBounme-Lao-OCR-v1.7.0.zip` (Lao R20 + Thai R3 + OpenThai 2.2 Detector + 🐣 Gemma word checker)

---

## 🧩 Install Chrome Extension (Offline)

1. Download and unzip `MaeBounme-Lao-OCR-v1.7.0.zip` (or use the `chrome-extension/` folder in this repo).
2. Open Chrome and navigate to `chrome://extensions/`.
3. Enable **Developer mode** (top right).
4. Click **Load unpacked** and select the unzipped folder.
5. Click the **MaeBounme** icon in your Chrome toolbar to open the Side Panel.

---

## 🐍 Python ONNX Inference

Ready-to-use ONNX models are located in `models/`:
- `models/det.onnx` — Text line detector (`1.70 MB`)
- `models/rec.onnx` — Lao + English recognizer (`11.83 MB`)
- `models/thai_rec.onnx` — Thai + English recognizer (`11.83 MB`)
- `models/dict.txt`, `models/thai_dict.txt` — Character dictionaries
- `models/lao_lexicon.json` — Offline Lao word lexicon

See [`examples/ocr_demo.py`](examples/ocr_demo.py) for a minimal inference example:

```bash
pip install onnxruntime opencv-python numpy
python examples/ocr_demo.py path/to/document.jpg
```

---

## ☕ Voluntary Support & Contact

This project is **100% Free & Open-Source (Apache-2.0)**, dedicated in memory of **แม่บุญมี (Mae Bounme)**.  
If it helps your work or studies, voluntary coffee support or feedback is warmly welcome:

- **Developer**: ໂກ້ (MaeBounme)
- **Facebook**: Chert Victor Sign
- **WhatsApp**: [+856 20 5959 2939](https://wa.me/8562059592939)

---

## 📄 License

Licensed under the [Apache License 2.0](LICENSE).
