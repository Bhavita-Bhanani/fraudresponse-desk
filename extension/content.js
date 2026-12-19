// content.js — FraudResponse Desk Content Script
// Runs on all pages. Sends page URL to background for passive analysis.
// Does NOT read page content or transmit any user data externally.

(function () {
  "use strict";

  // Send current tab URL to background service worker
  const currentUrl = window.location.href;
  if (currentUrl && currentUrl.startsWith("http")) {
    chrome.runtime.sendMessage(
      { type: "PAGE_URL_ANALYSIS", url: currentUrl },
      (response) => {
        if (chrome.runtime.lastError) {
          // Extension context invalidated — ignore silently
        }
      }
    );
  }

  // Listen for messages from popup requesting selected text
  chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (message.type === "GET_SELECTED_TEXT") {
      const selected = window.getSelection()
        ? window.getSelection().toString().trim()
        : "";
      sendResponse({ selectedText: selected });
    }
    return true;
  });
})();
