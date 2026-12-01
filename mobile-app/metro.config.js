const path = require("path");
const { getDefaultConfig } = require("expo/metro-config");

const config = getDefaultConfig(__dirname);
config.resolver.assetExts.push("onnx", "txt", "bin");

// Two apps from one code base: APP_VARIANT=lite (eas.json profile "preview-lite") builds the light app
// without the Gemma word checker; anything else builds the full app with it.
if (process.env.APP_VARIANT === "lite") {
  const lite = path.join(__dirname, "src", "services", "gemmaAssets.lite.ts");
  const upstream = config.resolver.resolveRequest;
  config.resolver.resolveRequest = (context, moduleName, platform) => {
    if (/(^|\/)gemmaAssets$/.test(moduleName)) return { type: "sourceFile", filePath: lite };
    return upstream ? upstream(context, moduleName, platform) : context.resolveRequest(context, moduleName, platform);
  };
}

module.exports = config;
