// Gemma word-checker files (full app). The light app is built with APP_VARIANT=lite: metro.config.js then
// swaps this file for gemmaAssets.lite.ts, so the 133 MB model is not bundled and the switch is hidden.
export const GEMMA_ASSETS: { model: number; tokenizer: any } | null = {
  model: require("../../assets/models/gemma_small.onnx"),
  tokenizer: require("../../assets/models/gemma_small_tokenizer.json"),
};
