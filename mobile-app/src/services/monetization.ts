/**
 * Mae Bounmee (Scan) — 100% Free & Open-Source (Apache-2.0)
 * Dedicated in loving memory of Mae Bounme (อุทิศส่วนกุศลแด่ แม่บุญมี).
 * Zero ads, zero paywalls, voluntary coffee donations only.
 */
export const DONATE_INFO = {
  IS_FREE_OPEN_SOURCE: true,
  // App Store rule 3.1.1 / 3.2.2: tips to a developer must go through Apple In-App Purchase, and bank-QR
  // donations are a common rejection reason -> the donate button is hidden in the iOS build.
  SHOW_DONATE_ON_IOS: false,
  // base for building WhatsApp links with our own message (wa.me/<number>?text=<message>)
  WHATSAPP_BASE: "https://wa.me/8562059592939",
  DEVELOPER_NAME: "ໂກ້ (MaeBounme)",
  FACEBOOK_NAME: "Chert Victor Sign",
  WHATSAPP_DISPLAY: "020 5959 2939",
  WHATSAPP_URL: "https://wa.me/8562059592939?text=%E0%BA%AA%E0%BA%B0%E0%BA%9A%E0%BA%B2%E0%BA%8D%E0%BA%94%E0%BA%B5%20MaeBounme%20Lao-OCR",
  BANK_LINES: [
    "🏦 ທະນາຄານ BCEL One (LAK): 092-12-00-xxxxx166-001",
    "💵 ທະນາຄານ BCEL One (USD): 022-12-xxxxx287"
  ]
};
