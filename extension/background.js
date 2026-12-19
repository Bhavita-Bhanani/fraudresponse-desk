// background.js — FraudResponse Desk Extension Service Worker (Manifest V3)

// Context menu: right-click to analyze selected text
chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: "analyzeSelectedText",
    title: "🛡️ Analyze with FraudResponse Desk",
    contexts: ["selection", "link", "page"],
  });
});

chrome.contextMenus.onClicked.addListener((info, tab) => {
  let textToAnalyze = "";
  if (info.selectionText) {
    textToAnalyze = info.selectionText;
  } else if (info.linkUrl) {
    textToAnalyze = info.linkUrl;
  } else if (tab && tab.url) {
    textToAnalyze = tab.url;
  }

  if (textToAnalyze) {
    // Store text for popup to pick up
    chrome.storage.local.set(
      { pendingAnalysis: textToAnalyze, analysisSource: "context_menu" },
      () => {
        // Open popup
        chrome.action.openPopup().catch(() => {
          // openPopup may fail in some contexts; silently continue
        });
      }
    );
  }
});

// Listen for messages from content script
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === "PAGE_URL_ANALYSIS") {
    // Content script sends current page URL for analysis
    chrome.storage.local.set({
      pendingAnalysis: message.url,
      analysisSource: "page_load",
    });
    sendResponse({ status: "received" });
  }
  return true;
});
