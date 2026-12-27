let chinese = false;
export function language(zh) {
  chinese = zh;
}
export function t(en, zh) {
  return chinese ? zh : en;
}
export function q(sel) {
  return document.querySelector(sel);
}
export function qa(sel) {
  return Array.from(document.querySelectorAll(sel));
}
export const fixed = (v, p = 2) => v.toFixed(p);
export const signed = (v, p = 2) =>
  (v > 0 ? "+" : v < 0 ? "−" : "") + fixed(Math.abs(v), p);
export const pct = (v, p = 1) => (100 * v).toFixed(p) + "%";
export const digits = (v) => Number(v).toLocaleString("en-US");
export function esc(s) {
  return String(s).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
}

const icons = {
  external: "M5 19 19 5M6 5h13v13",
  arrow: "M4 12h16m-6-6 6 6-6 6",
  down: "M6 9l6 6 6-6",
  reset: "M4 10a8 8 0 1 1 1 7M4 4v6h6",
  close: "M6 6l12 12m0-12L6 18",
  draw: "M3 6h3c5 0 5 12 11 12h4m-3-3 3 3-3 3M3 18h3c2 0 3-2 4-4m4-5c1-2 2-3 4-3h3m-3-3 3 3-3 3",
  save: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  edit: "M4 20l4-1 12-12-3-3L5 16l-1 4Zm10-13 3 3M12 20h8",
  grid: "M4 4h6v6H4V4zm10 0h6v6h-6V4zM4 14h6v6H4v-6zm10 0h6v6h-6v-6z",
  flow: "M3 5c10 0 7 13 18 13M3 18C13 18 11 5 21 5M3 12h18",
  info: "M12 11v5m0-9v.3m9 4.7a9 9 0 1 1-18 0 9 9 0 1 1 18 0",
  left: "M14 5l-7 7 7 7",
  next: "M10 5l7 7-7 7",
  play: "M6 4v16l14-8L6 4Z",
  chart: "M4 19h16M6 15V9m6 6V4m6 11v-3",
  sliders: "M3 8h5m4 0h9M3 16h11m4 0h3M8 5v6m10 2v6",
};
export function icon(key, size = 18) {
  return `<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[key]}"/></svg>`;
}
export function logo() {
  return `<svg aria-hidden="true" width="36" height="36" viewBox="0 0 40 40"><rect width="40" height="40" rx="10" fill="#244dd9"/><g fill="none" stroke-width="3.5" stroke-linecap="round"><path d="M7 14C16 14 20 7 33 9M7 22C19 22 22 14 33 17" stroke="white"/><path d="M7 30C20 31 24 22 33 25" stroke="#74f1bd"/></g></svg>`;
}
export function armName(key) {
  const names = {
    neural: t("Neural", "神经模型"),
    additive: t("Additive", "线性加性"),
    aware: t("Exposure-tuned", "曝光微调"),
    collapsed: t("Averaged neural", "人群平均"),
    pooled: t("Pooled", "热门度"),
    gibbs: t("Gibbs", "Gibbs"),
    uniform: t("Uniform", "均匀随机"),
  };
  return names[key] ?? key;
}
export function campaign(key) {
  return {
    all: t("All", "综合"),
    men: t("Men", "男装"),
    women: t("Women", "女装"),
    toy: t("Sandbox", "自定义"),
  }[key];
}
export function segment(id, label, values, current, css = "") {
  return `<div class="segment ${css}" id="${id}" role="group" aria-label="${esc(label)}">${values.map(([key, name]) => `<button type="button" data-value="${esc(key)}" aria-pressed="${String(key) === String(current)}">${name}</button>`).join("")}</div>`;
}
export function bindSegment(id, callback) {
  const el = q("#" + id);
  el.querySelectorAll("button").forEach(
    (b) =>
      (b.onclick = () => {
        if (b.getAttribute("aria-pressed") === "true") return;
        el.querySelectorAll("button").forEach((c) =>
          c.setAttribute("aria-pressed", String(c === b)),
        );
        callback(b.dataset.value);
        const live = q("#" + id);
        if (live !== el)
          live
            ?.querySelector('[aria-pressed="true"]')
            ?.focus({ preventScroll: true });
      }),
  );
}
export function rangeInput(id, min, max, step, value, label) {
  return `<input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}" aria-label="${esc(label)}">`;
}
export function fillRange(el, value, spoken) {
  if (value !== undefined) el.value = String(value);
  el.style.setProperty(
    "--fill",
    pct(
      (Number(el.value) - Number(el.min)) / (Number(el.max) - Number(el.min)),
      3,
    ),
  );
  if (spoken) el.setAttribute("aria-valuetext", spoken);
}
export function save(name, text, type = "text/csv;charset=utf-8") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
export function table(headers, rows, cls = "") {
  return `<table class="${cls}"><thead><tr>${headers.map((c) => `<th scope="col">${c}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((v, i) => (i ? `<td>${v}</td>` : `<th scope="row">${v}</th>`)).join("")}</tr>`).join("")}</tbody></table>`;
}
export const site = "https://github.com/EeeEricxiao/slatetide";
export function source(path, title) {
  return `<a class="source" href="${site}/blob/main/${path}" target="_blank" rel="noopener">${title} ${icon("external", 13)}</a>`;
}
