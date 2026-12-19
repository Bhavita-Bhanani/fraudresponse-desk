/**
 * popup.js — FraudResponse Desk Extension
 * Zero-latency local phishing & URL analysis.
 * No external API calls — all logic runs in-browser.
 */

"use strict";

// ─────────────────────────────────────────────────────────────────────────────
// LOCALIZATION
// ─────────────────────────────────────────────────────────────────────────────
const I18N = {
  en: {
    grabUrl:      "Grab Page URL",
    grabText:     "Grab Selected Text",
    inputLabel:   "Paste suspicious message or link:",
    analyzeBtn:   "🔍 Analyze for Fraud",
    analyzing:    "Analyzing…",
    redFlags:     "🚩 Red Flags",
    urlsFound:    "🔗 URLs Detected",
    riskLevel:    "Risk Level:",
    hybridScore:  "Hybrid Risk Score",
    mlScore:      "ML Signals Score",
    urlScore:     "URL Risk Score",
    escalateBtn:  "🚨 Open FraudResponse Desk",
    resetBtn:     "🔄 New Scan",
    scamVerdict:  "🚨 SCAM / FRAUD DETECTED",
    safeVerdict:  "✅ Appears Safe",
    medVerdict:   "⚠️ Suspicious — Verify",
    noInput:      "Please paste a message or link to analyze.",
    noFlags:      "No strong phishing signals detected.",
  },
  ur: {
    grabUrl:      "صفحہ URL لیں",
    grabText:     "منتخب متن لیں",
    inputLabel:   "مشکوک پیغام یا لنک چسپاں کریں:",
    analyzeBtn:   "🔍 فراڈ چیک کریں",
    analyzing:    "جانچ جاری ہے…",
    redFlags:     "🚩 خطرے کی علامات",
    urlsFound:    "🔗 لنک ملے",
    riskLevel:    "خطرے کی سطح:",
    hybridScore:  "مجموعی خطرہ اسکور",
    mlScore:      "ML سگنل اسکور",
    urlScore:     "URL خطرہ",
    escalateBtn:  "🚨 FraudResponse Desk کھولیں",
    resetBtn:     "🔄 نئی اسکین",
    scamVerdict:  "🚨 فراڈ / گھوٹالہ ملا",
    safeVerdict:  "✅ محفوظ لگتا ہے",
    medVerdict:   "⚠️ مشکوک — تصدیق کریں",
    noInput:      "براہ کرم پیغام یا لنک چسپاں کریں۔",
    noFlags:      "کوئی بڑا خطرہ نہیں ملا۔",
  },
};

let currentLang = "en";

function t(key) {
  return (I18N[currentLang] || I18N.en)[key] || key;
}

function applyI18n() {
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    el.textContent = t(key);
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// PHISHING DETECTION ENGINE  (runs locally, zero API calls)
// ─────────────────────────────────────────────────────────────────────────────

const SUSPICIOUS_TLDS = new Set([
  "xyz","top","click","tk","zip","ml","ga","cf","pw","cc",
  "live","site","shop","online","info","biz","link","vip",
  "win","loan","work","review","bid","trade","racing","party",
]);

const SHORTENERS = new Set([
  "bit.ly","tinyurl.com","goo.gl","ow.ly","t.co","is.gd",
  "rb.gy","cutt.ly","shorturl.at","tiny.cc",
]);

const LEGIT_DOMAINS = new Set([
  "jazzcash.com.pk","easypaisa.com.pk","hbl.com","ubl.com.pk",
  "meezanbank.com","bankalfalah.com","mcb.com.pk","bop.com.pk",
  "bisp.gov.pk","nadra.gov.pk","pta.gov.pk","fia.gov.pk",
  "fbr.gov.pk","sbp.org.pk","ptcl.com.pk","jazz.com.pk",
  "telenor.com.pk","ufone.com","zong.com.pk","daraz.pk",
  "play.google.com","apps.apple.com",
]);

const BANKING_KEYWORDS = [
  "jazzcash","jazzkas","jazz-cash","easypaisa","easy-paisa",
  "hbl","ubl","meezan","alfalah","mcb","bop","bisp",
  "ehsaas","nadra","pta","fia","fbr","sbp",
];

const URGENCY_TOKENS = [
  "urgent","immediately","now","hurry","expire","expires","expired",
  "within","hours","minutes","deadline","final warning","blocked",
  "suspended","freeze","frozen","disconnected","verify now",
  "claim now","limited time","fauri","turant","abhi","jaldi",
  "band","warna","khatre","tasdeeq",
];

const OTP_PATTERNS = [
  /\botp\b/i, /\bpin\b/i, /\bpassword\b/i, /\bpasscode\b/i,
  /\bverification\s+code\b/i, /\bshare.*code\b/i, /\bcode.*share\b/i,
  /\btasdeeq.*code\b/i, /one.time/i,
];

const URL_REGEX = /https?:\/\/[^\s<>"']+|www\.[^\s<>"']+/gi;

function extractUrls(text) {
  return (text.match(URL_REGEX) || []).map((u) => u.trim());
}

function getHostname(url) {
  try {
    const u = url.startsWith("http") ? url : "http://" + url;
    return new URL(u).hostname.toLowerCase();
  } catch (_) {
    return url.toLowerCase();
  }
}

function getTld(hostname) {
  const parts = hostname.split(".");
  return parts.length >= 2 ? parts[parts.length - 1].toLowerCase() : "";
}

function isWhitelisted(hostname) {
  if (LEGIT_DOMAINS.has(hostname)) return true;
  for (const d of LEGIT_DOMAINS) {
    if (hostname.endsWith("." + d)) return true;
  }
  return false;
}

function analyzeUrl(url) {
  const hostname = getHostname(url);
  const flags = [];
  let score = 0;

  if (isWhitelisted(hostname)) {
    return { url, score: 0, flags: ["✅ Verified legitimate domain"], safe: true };
  }

  if (url.startsWith("http://")) {
    flags.push("🔓 Unencrypted HTTP link");
    score += 10;
  }

  // IP URL
  if (/^https?:\/\/\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}/.test(url)) {
    flags.push("🖥️ IP address URL — hides real domain");
    score += 30;
  }

  // Shortener
  if (SHORTENERS.has(hostname)) {
    flags.push(`🔀 URL shortener: ${hostname}`);
    score += 20;
  }

  // Suspicious TLD
  const tld = getTld(hostname);
  if (SUSPICIOUS_TLDS.has(tld)) {
    flags.push(`⚠️ Suspicious TLD: .${tld}`);
    score += 25;
  }

  // Brand spoofing
  for (const kw of BANKING_KEYWORDS) {
    if (hostname.includes(kw)) {
      flags.push(`🏦 Brand spoofing: '${kw}' in fake domain`);
      score += 35;
      break;
    }
  }

  // Excessive subdomains
  if ((hostname.match(/\./g) || []).length >= 4) {
    flags.push("🌐 Excessive subdomains — domain masking");
    score += 15;
  }

  // Credential params in query string
  if (/cnic|pin|otp|password|account/i.test(url)) {
    flags.push("🔑 URL requests credential data (CNIC/OTP/PIN)");
    score += 20;
  }

  // Long URL
  if (url.length > 100) {
    flags.push(`📏 Long URL (${url.length} chars) — possible obfuscation`);
    score += 8;
  }

  if (flags.length === 0) flags.push("ℹ️ No specific URL phishing signals");

  return { url, score: Math.min(score, 100), flags, safe: score < 20 };
}

function analyzeText(text) {
  const textLower = text.toLowerCase();
  const flags = [];
  let mlScore = 0;

  // OTP/PIN sharing
  for (const pat of OTP_PATTERNS) {
    if (pat.test(textLower)) {
      flags.push("🔑 OTP/PIN sharing request detected");
      mlScore += 30;
      break;
    }
  }

  // Urgency tokens
  let urgencyCount = 0;
  for (const token of URGENCY_TOKENS) {
    if (textLower.includes(token)) urgencyCount++;
  }
  if (urgencyCount >= 3) {
    flags.push(`🚨 High urgency language (${urgencyCount} indicators)`);
    mlScore += 25;
  } else if (urgencyCount >= 1) {
    flags.push(`⏰ Urgency language (${urgencyCount} indicator)`);
    mlScore += 10;
  }

  // Financial credential keywords
  const financialKw = [
    "cnic","account number","iban","card number","cvv","atm",
    "debit","credit","jazzcash","easypaisa","bisp","ehsaas","8171",
  ];
  let finCount = 0;
  for (const kw of financialKw) {
    if (textLower.includes(kw)) finCount++;
  }
  if (finCount >= 2) {
    flags.push(`💳 ${finCount} financial credential keywords`);
    mlScore += 20;
  }

  // Pakistani scam patterns
  if (/bisp|ehsaas|kafaalat|8171/i.test(text)) {
    flags.push("🏛️ BISP/Ehsaas reference — verify via official 8171 only");
    mlScore += 15;
  }

  // Digit density (OTP patterns)
  const digits = (text.match(/\d/g) || []).length;
  const dDensity = digits / Math.max(text.length, 1);
  if (dDensity > 0.12) {
    flags.push("🔢 High digit density — possible OTP/CNIC pattern");
    mlScore += 10;
  }

  // Uppercase ratio
  const alphaChars = text.replace(/[^a-zA-Z]/g, "");
  if (alphaChars.length > 10) {
    const upperRatio = (text.replace(/[^A-Z]/g, "").length) / alphaChars.length;
    if (upperRatio > 0.35) {
      flags.push("📢 Excessive uppercase — alarm tactic");
      mlScore += 10;
    }
  }

  if (flags.length === 0) flags.push(t("noFlags"));

  return { mlScore: Math.min(mlScore, 100), flags };
}

function runFullAnalysis(text) {
  const urls = extractUrls(text);
  const textAnalysis = analyzeText(text);

  let maxUrlScore = 0;
  const urlResults = urls.map((u) => {
    const r = analyzeUrl(u);
    if (r.score > maxUrlScore) maxUrlScore = r.score;
    return r;
  });

  const hybridScore = Math.min(
    0.6 * textAnalysis.mlScore + 0.4 * maxUrlScore,
    100
  );

  // Prompt injection check (local)
  const injectionPatterns = [
    /ignore\s+(all\s+)?previous\s+instructions?/i,
    /system\s+prompt/i,
    /act\s+as\s+(a|an|the)/i,
    /jailbreak/i,
    /override\s+system/i,
  ];
  const isInjection = injectionPatterns.some((p) => p.test(text));

  const riskLevel =
    hybridScore >= 80 ? "CRITICAL" :
    hybridScore >= 60 ? "HIGH" :
    hybridScore >= 35 ? "MEDIUM" : "LOW";

  return {
    hybridScore: Math.round(hybridScore),
    mlScore: Math.round(textAnalysis.mlScore),
    urlScore: Math.round(maxUrlScore),
    riskLevel,
    isScam: hybridScore >= 50,
    flags: textAnalysis.flags,
    urls,
    urlResults,
    isInjection,
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// UI HELPERS
// ─────────────────────────────────────────────────────────────────────────────

const FRAUDRESPONSE_URL = "http://localhost:8501"; // local dev; update for production

function setBar(barId, valId, score) {
  const bar = document.getElementById(barId);
  const val = document.getElementById(valId);
  if (bar) bar.style.width = score + "%";
  if (val) val.textContent = score;
}

function renderResults(analysis) {
  const resultsEl   = document.getElementById("results");
  const loadingEl   = document.getElementById("loading");
  const bannerEl    = document.getElementById("verdict-banner");
  const iconEl      = document.getElementById("verdict-icon");
  const titleEl     = document.getElementById("verdict-title");
  const subEl       = document.getElementById("verdict-sub");
  const badgeEl     = document.getElementById("risk-badge");
  const injBadgeEl  = document.getElementById("injection-badge");
  const flagsListEl = document.getElementById("flags-list");
  const urlsSectEl  = document.getElementById("urls-section");
  const urlsListEl  = document.getElementById("urls-list");

  loadingEl.classList.add("hidden");
  resultsEl.classList.remove("hidden");

  // Verdict banner
  bannerEl.className = "verdict-banner " +
    (analysis.isScam ? "scam" : analysis.hybridScore >= 35 ? "medium" : "safe");
  iconEl.textContent = analysis.isScam ? "🚨" : analysis.hybridScore >= 35 ? "⚠️" : "✅";
  titleEl.textContent = analysis.isScam ? t("scamVerdict") :
    analysis.hybridScore >= 35 ? t("medVerdict") : t("safeVerdict");
  subEl.textContent = `Score: ${analysis.hybridScore}/100`;

  // Score bars
  setBar("bar-hybrid", "val-hybrid", analysis.hybridScore);
  setBar("bar-ml",     "val-ml",     analysis.mlScore);
  setBar("bar-url",    "val-url",    analysis.urlScore);

  // Risk badge
  badgeEl.textContent = analysis.riskLevel;
  badgeEl.className   = "risk-badge " + analysis.riskLevel;

  // Injection badge
  if (analysis.isInjection) {
    injBadgeEl.classList.remove("hidden");
  } else {
    injBadgeEl.classList.add("hidden");
  }

  // Red flags
  flagsListEl.innerHTML = "";
  for (const flag of analysis.flags.slice(0, 8)) {
    const li = document.createElement("li");
    li.textContent = flag;
    flagsListEl.appendChild(li);
  }

  // URL results
  if (analysis.urls.length > 0) {
    urlsSectEl.classList.remove("hidden");
    urlsListEl.innerHTML = "";
    for (const ur of analysis.urlResults) {
      const li = document.createElement("li");
      li.textContent = ur.url.length > 55 ? ur.url.slice(0, 55) + "…" : ur.url;
      li.title = `Score: ${ur.score} | ${ur.flags[0] || ""}`;
      li.style.color = ur.score >= 50 ? "#C0392B" : ur.score >= 20 ? "#E67E22" : "#27AE60";
      urlsListEl.appendChild(li);
    }
  } else {
    urlsSectEl.classList.add("hidden");
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// EVENT LISTENERS
// ─────────────────────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
  const inputEl    = document.getElementById("user-input");
  const charEl     = document.getElementById("char-count");
  const analyzeBtn = document.getElementById("btn-analyze");
  const grabUrlBtn = document.getElementById("btn-grab-url");
  const grabTxtBtn = document.getElementById("btn-grab-text");
  const escBtn     = document.getElementById("btn-escalate");
  const resetBtn   = document.getElementById("btn-reset");
  const loadingEl  = document.getElementById("loading");
  const resultsEl  = document.getElementById("results");
  const langEnBtn  = document.getElementById("btn-lang-en");
  const langUrBtn  = document.getElementById("btn-lang-ur");

  applyI18n();

  // Character counter
  inputEl.addEventListener("input", () => {
    charEl.textContent = inputEl.value.length;
  });

  // Language toggle
  langEnBtn.addEventListener("click", () => {
    currentLang = "en";
    langEnBtn.classList.add("active");
    langUrBtn.classList.remove("active");
    applyI18n();
  });
  langUrBtn.addEventListener("click", () => {
    currentLang = "ur";
    langUrBtn.classList.add("active");
    langEnBtn.classList.remove("active");
    applyI18n();
  });

  // Grab current tab URL
  grabUrlBtn.addEventListener("click", () => {
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
      if (tabs[0] && tabs[0].url) {
        inputEl.value = tabs[0].url;
        charEl.textContent = inputEl.value.length;
      }
    });
  });

  // Grab selected text from page
  grabTxtBtn.addEventListener("click", () => {
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
      if (!tabs[0]) return;
      chrome.tabs.sendMessage(
        tabs[0].id,
        { type: "GET_SELECTED_TEXT" },
        (response) => {
          if (chrome.runtime.lastError) return;
          if (response && response.selectedText) {
            inputEl.value = response.selectedText;
            charEl.textContent = inputEl.value.length;
          }
        }
      );
    });
  });

  // Analyze button
  analyzeBtn.addEventListener("click", () => {
    const text = inputEl.value.trim();
    if (!text) {
      alert(t("noInput"));
      return;
    }

    // Show loading
    resultsEl.classList.add("hidden");
    loadingEl.classList.remove("hidden");

    // Small timeout for UI responsiveness
    setTimeout(() => {
      try {
        const analysis = runFullAnalysis(text);
        renderResults(analysis);
      } catch (err) {
        loadingEl.classList.add("hidden");
        resultsEl.classList.remove("hidden");
        document.getElementById("verdict-title").textContent = "Analysis error: " + err.message;
      }
    }, 150);
  });

  // Escalate to FraudResponse Desk
  escBtn.addEventListener("click", () => {
    chrome.tabs.create({ url: FRAUDRESPONSE_URL });
  });

  // Reset
  resetBtn.addEventListener("click", () => {
    inputEl.value = "";
    charEl.textContent = "0";
    resultsEl.classList.add("hidden");
    loadingEl.classList.add("hidden");
  });

  // Check for pending analysis from context menu
  chrome.storage.local.get(["pendingAnalysis"], (data) => {
    if (data.pendingAnalysis) {
      inputEl.value = data.pendingAnalysis;
      charEl.textContent = inputEl.value.length;
      chrome.storage.local.remove("pendingAnalysis");
      // Auto-trigger analysis
      analyzeBtn.click();
    }
  });
});
