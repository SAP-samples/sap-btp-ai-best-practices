import NavigationLayoutMode from "@ui5/webcomponents-fiori/dist/types/NavigationLayoutMode.js";
import { pageRouter } from "./router.js";

function handleNavigation() {
  const nl1 = document.querySelector("#nl1");
  const startButton = document.querySelector("#startButton");
  const sn1 = document.querySelector("#sn1");

  startButton.addEventListener("click", () => {
    nl1.mode = nl1.isSideCollapsed() ? NavigationLayoutMode.Expanded : NavigationLayoutMode.Collapsed;
  });

  // Items carry an `href`, so UI5 renders them as real links and the browser
  // would reload the whole app on click. Cancel the item's (cancelable) UI5
  // `click` event to stop the native navigation and route client-side instead.
  // The router re-applies the selection highlight after every navigation.
  // Ctrl/Cmd-click still opens a new tab; `target` items stay native links.
  sn1.addEventListener("click", (event) => {
    if (!(event instanceof CustomEvent)) return; // native DOM click, not the UI5 item event
    const item = event.target;
    const href = item?.getAttribute?.("href");
    if (!href || item.getAttribute("target")) return;
    if (event.detail?.ctrlKey || event.detail?.metaKey) return;

    event.preventDefault();
    const pageName = href.replace("#", "").replace("/", "");
    pageRouter.navigate(`/${pageName}`);
  });
}

export { handleNavigation };
