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
- **🐣 Optional Gemma AI Word Checker (Web App, Chrome Extension, Android — new)** — An on/off choice next to the Scan button. When on, a Lao-tuned Gemma model picks the right word among the OCR's own alternatives (it can never invent text) and only changes a word when it is very sure. The small model (133 MB) runs offline on the device's CPU in all three apps; the web app can also use the large model on an NVIDIA GPU.

### 🆕 What's new (December 2026)
- **Lao Round 20 recognizer** (web app, Chrome extension v1.7.0, Android app v1.10.0, `models/rec.onnx`): trained on full document pages with all 343 Lao fonts. Accuracy per character: Lao books 99.99% • government PDFs 99.94% • real documents 99.4% • special terms 99.0% • unseen fonts 95.2%.
- **Gemma word checker for the web app** (optional, off by default): `models/gemma-lao-corrector-lora/` is a LoRA adapter (48 MB) for [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) (Apache-2.0, ~10 GB, downloaded automatically on first use or placed in `models/gemma-4-E2B-it/`). Needs an NVIDIA GPU with ~10 GB free; the OCR works without it. Code: `webapp/lao_ocr/llm_correct.py`.
  - On held-out OCR errors it fixes ~40% of fixable words while changing only 0.6% of correct words. On already-clean documents the gain is small, so it is best for unusual fonts or blurry scans.
- **Small Gemma word checker in every app** ("🐣 Gemma" switch, off by default): Gemma 3 270M distilled from the large checker, vocabulary cut to the 24,749 tokens Lao OCR needs, int8 ONNX (133 MB, `chrome-extension/models/lao_gemma_small/`, stored as 2 parts because of GitHub's 100 MB file limit). Runs fully offline on CPU: web app (`🐣 Gemma เล็ก`), Chrome extension (WASM, ~0.25 s per checked line) and the Android app. It changes a word only when ≥ 95% sure (held-out: 24–30% of fixable errors fixed, 0.7% of correct words changed), so on clean pages it usually changes nothing.
  - Shared JS code: `chrome-extension/lao_gemma_small.js` (= `mobile-app/src/services/laoGemmaSmall.js`); Python: `webapp/lao_ocr/llm_correct.py` `SmallCorrector`, export script `webapp/lao_ocr/llm_export.py`.
  - Building the Android app from source: `npm install` joins the model into `mobile-app/assets/models/gemma_small.onnx` (`scripts/join-gemma-model.js`).

---

## 📦 Downloads (Releases)

Check the **[Releases](https://github.com/Banchert/MaeBounme-Lao-OCR/releases)** page to download ready-to-use packages:
- **Android App (`.apk`)**: `MaeBounme-Lao-OCR-v1.10.0.apk` (Lao R20 + Thai R3 All-1,256-Fonts 99.5% + OpenThai 2.2 Detector + 🐣 Gemma word checker + Lao syllable checker + Confidence Underlines)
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
