// Light or dark. Follows the device until someone picks one, then remembers the choice. Loaded before the page draws, so it never flashes.
(() => {
  const root = document.documentElement, device = matchMedia("(prefers-color-scheme: dark)"); let picked = null;
  try { picked = localStorage.getItem("theme"); } catch { /* storage can be blocked; the switch still works for this page */ }
  const dark = () => picked ? picked === "dark" : device.matches;
  const show = () => { root.dataset.theme = dark() ? "dark" : "light"; document.querySelector(".theme")?.setAttribute("aria-checked", dark()); dispatchEvent(new Event("palette")); };
  show(); device.addEventListener("change", show);
  addEventListener("storage", e => { if (e.key === "theme") { picked = e.newValue; show(); } });
  addEventListener("DOMContentLoaded", () => { const b = document.querySelector(".theme"); b.hidden = false; show(); b.addEventListener("click", () => { picked = dark() ? "light" : "dark"; try { localStorage.setItem("theme", picked); } catch { /* see above */ } show(); }); });
})();
