import { Kernel } from "./kernel.mjs";
import { makeLab, renderLab } from "./lab.mjs";
import { renderStudy } from "./study.mjs";
import { renderLimits } from "./limits.mjs";
import { t, q, logo, icon, language, site } from "./ui.mjs";

export async function mount(data) {
  const url = new URL(location.href);
  let zh = url.searchParams.get("lang") === "zh";
  const lab = makeLab();
  const study = { budget: 3, minutes: 30, reference: "neural", window: 50 };
  const limits = { strength: 75, rms: 1, regime: "shared", world: "aligned" };
  const raw = Uint8Array.from(atob(data.wasm), (c) => c.charCodeAt(0));
  const kernel = await Kernel.load(raw);
  function render() {
    language(zh);
    document.documentElement.lang = zh ? "zh-CN" : "en";
    const pages = {
      lab: t("Policy lab", "策略实验"),
      study: t("Field study", "实证评估"),
      limits: t("Interference", "同页干扰"),
    };
    const name = location.hash.slice(1);
    const page = Object.hasOwn(pages, name) ? name : "lab";
    document.title = "SlateTide · " + pages[page];
    q("#site").innerHTML = `<header><div class="wrap mast">
    <a class="brand" href="#lab">${logo()}SlateTide</a>
    <nav>${Object.entries(pages)
      .map(
        ([key, label]) =>
          `<a href="#${key}" ${page === key ? 'aria-current="page"' : ""}>${label}</a>`,
      )
      .join("")}</nav>
    <div class="right-nav">
     <button id="language" type="button" lang="${zh ? "en" : "zh-CN"}">${zh ? "English" : "中文"}</button>
     <a href="${site}" target="_blank" rel="noopener">GitHub ${icon("external", 15)}</a>
    </div>
   </div></header>
   <main class="wrap" data-page="${page}"></main>
   <footer class="wrap">
    <div><span class="live"></span>${t("Local computation", "本地计算")} · WebAssembly</div>
    <div><a href="https://huggingface.co/datasets/zozonext/open-bandit" target="_blank" rel="noopener">Open Bandit Dataset</a> · ZOZO, Inc. · <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a></div>
    <div><a href="${site}/blob/main/study/DATA.md" target="_blank" rel="noopener">${t("Data & credits", "数据与署名")}</a> · <a href="${site}/blob/main/LICENSE" target="_blank" rel="noopener">MIT</a> · v0.1.0</div>
   </footer>`;
    q("#language").onclick = () => {
      zh = !zh;
      url.searchParams.set("lang", zh ? "zh" : "en");
      url.hash = location.hash;
      try {
        history.replaceState(null, "", url.href);
      } catch {
        /* Some local files prohibit changes to query strings. */
      }
      render();
      q("#language").focus({ preventScroll: true });
    };
    if (page === "study") renderStudy(study, data);
    else if (page === "limits") renderLimits(limits, data);
    else renderLab(lab, kernel, data);
    document.querySelectorAll(".scroll").forEach((el) => {
      el.tabIndex = 0;
      el.setAttribute("role", "region");
      el.setAttribute(
        "aria-label",
        el.closest("details,section").querySelector("summary,h2").textContent,
      );
    });
  }
  window.addEventListener("hashchange", () => {
    render();
    window.scrollTo({ top: 0, behavior: "instant" });
  });
  render();
  document.body.dataset.ready = "yes";
}
