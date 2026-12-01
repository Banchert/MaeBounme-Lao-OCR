// The Gemma word-checker model (assets/models/gemma_small.onnx, 133 MB) is stored on GitHub only once, as
// two parts in chrome-extension/models/lao_gemma_small/ (GitHub's 100 MB file limit). This joins them into
// the app's assets after `npm install`; it does nothing when the file already exists.
const fs = require("fs");
const path = require("path");

const dir = path.join(__dirname, "..", "assets", "models");
const out = path.join(dir, "gemma_small.onnx");
const sources = [
  dir,
  path.join(__dirname, "..", "..", "chrome-extension", "models", "lao_gemma_small"),
  path.join(__dirname, "..", "..", "lao-ocr-chrome-extension", "models", "lao_gemma_small"),
];
if (!fs.existsSync(out)) {
  for (const src of sources) {
    const parts = [0, 1].map((i) => path.join(src, src === dir ? `gemma_small.onnx.${i}` : `model.onnx.${i}`));
    if (parts.every((p) => fs.existsSync(p))) {
      fs.writeFileSync(out, Buffer.concat(parts.map((p) => fs.readFileSync(p))));
      console.log("joined", out, "from", src);
      break;
    }
  }
  if (!fs.existsSync(out)) console.warn("gemma_small.onnx not found: the Gemma word checker will be unavailable");
}
