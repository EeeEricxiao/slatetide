import { t, pct, icon, fixed } from "./ui.mjs";

const tiles = [
  ["Orbit", "#80a9ff", "#204bd3"],
  ["Flora", "#73dec2", "#086353"],
  ["Arch", "#ffa87a", "#b43b12"],
  ["Echo", "#c4abff", "#6332bc"],
  ["Fold", "#ff8ba6", "#a52052"],
  ["Dune", "#f7db78", "#946306"],
];

export function itemName(i, toy) {
  return toy
    ? tiles[i][0]
    : `${t("Item", "商品")} ${String(i).padStart(2, "0")}`;
}
export function art(i, size = 40) {
  const which = i % 6;
  const [, light, dark] = tiles[which];
  const rings = Array.from({ length: 5 }, (_, r) => r);
  const pattern = [
    `<circle cx="21" cy="21" r="13" fill="#ecf3ff"/>${rings.map((k) => `<ellipse cx="32" cy="33" rx="${21 + k * 4}" ry="${6 + k * 2}" transform="rotate(-42 32 33)" fill="none" stroke="${dark}" stroke-width="2.8"/>`).join("")}`,
    `<g fill="${dark}">${Array.from({ length: 9 }, (_, k) => `<ellipse cx="32" cy="18" rx="6.1" ry="14.8" transform="rotate(${k * 40} 32 32)"/>`).join("")}</g><circle cx="32" cy="32" r="8" fill="#f4ffda"/>`,
    `<circle cx="48" cy="14" r="8" fill="#ffe9bf"/>${rings.map((k) => `<path stroke="${dark}" stroke-width="3.6" fill="none" d="M${6 + k * 5.5} 66V42a${26 - k * 5.5} ${26 - k * 5.5} 0 0 1 ${52 - k * 11} 0V66"/>`).join("")}`,
    `<path fill="${dark}" d="M0 1h32v31a32 32 0 0 1-32-31m32 0h32a32 32 0 0 1-32 31M0 32h32a32 32 0 0 1-32 32m32-32h32v32a32 32 0 0 1-32-32"/><circle fill="#fff6e1" cx="32" cy="32" r="6"/>`,
    `<path fill="${dark}" d="M6 20 32 5l26 15-26 15ZM6 32l26 15 26-15v12L32 59 6 44Z"/><path d="M6 20v12l26 15V35z" fill="#fff0e0"/>`,
    `<circle cx="17" cy="17" r="10" fill="#fff5d3"/>${rings.map((k) => `<path fill="none" stroke="${dark}" stroke-width="3.6" d="M-6 ${34 + k * 6} C19 ${47 + k * 6} 41 ${9 + k * 6} 71 ${20 + k * 6}"/>`).join("")}`,
  ][which];
  return `<svg class="art" aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 64 64"><rect width="64" height="64" fill="${light}"/>${pattern}</svg>`;
}

export function ranking(result, toy) {
  const { n, m } = result;
  const entries = Array.from({ length: n }, (_, i) => {
    const w = [m[i], m[n + i], m[2 * n + i]];
    return { i, name: itemName(i, toy), w, total: w[0] + w[1] + w[2] };
  });
  if (!toy) entries.sort((a, b) => b.total - a.total || a.i - b.i);
  return entries;
}

export function leaders(entries) {
  if (entries.length <= 6) return entries;
  const rest = entries.slice(5);
  const w = [0, 1, 2].map((j) => rest.reduce((v, r) => v + r.w[j], 0));
  return [
    ...entries.slice(0, 5),
    {
      i: -1,
      name: `${t("Other", "其余")} ${rest.length}`,
      w,
      total: w[0] + w[1] + w[2],
    },
  ];
}

// Stack three outgoing bands per source and six incoming bands per position.
// No minimum thickness is added. Each target has height 'unit'.
export function ribbons(rows) {
  const unit = 74,
    height = 354,
    left = 6,
    right = 604;
  const ports = [0, 1, 2].map((j) => (height * (j + 0.5)) / 3 - unit * 0.5);
  // Each side has a shared pixels-per-unit scale. Leave room at the left
  // even when the remainder accounts for more than one expected item.
  const rowHeight = height / rows.length;
  const sourceUnit = (rowHeight - 9) / Math.max(1, ...rows.map((r) => r.total));
  const sizes = rows.map((r) => r.total * sourceUnit);
  const starts = sizes.map((v, i) => (i + 0.5) * rowHeight - v / 2);
  const bands = [];
  const points = [];
  rows.forEach((p, r) => {
    let y0 = starts[r];
    const color = p.i < 0 ? "#8190a9" : tiles[r][1];
    for (let j = 0; j < 3; j++) {
      const w = p.w[j];
      const y1 = ports[j],
        h1 = w * unit;
      const h0 = p.total > 0 ? (sizes[r] * w) / p.total : 0;
      if (w > 0) {
        const d = `M${left} ${y0}C246 ${y0} 365 ${y1} ${right} ${y1}v${h1}C365 ${y1 + h1} 246 ${y0 + h0} ${left} ${y0 + h0}Z`;
        bands.push({
          w,
          html: `<path data-band="${r}" class="band" fill="${color}" d="${d}"/>`,
        });
        points.push(
          `<rect data-port="${r}" x="604" y="${y1}" width="6" height="${h1}" fill="${color}"/>`,
        );
      }
      y0 += h0;
      ports[j] += h1;
    }
    points.push(
      `<rect data-port="${r}" y="${starts[r]}" x="0" width="6" height="${sizes[r]}" fill="${color}"/>`,
    );
  });
  return `<svg class="ribbons" aria-hidden="true" preserveAspectRatio="none" viewBox="0 0 610 ${height}">${bands
    .sort((a, b) => b.w - a.w)
    .map((b) => b.html)
    .join("")}${points.join("")}</svg>`;
}

export function sourceRows(rows) {
  return rows
    .map((r, pos) => {
      const many = r.i === -1;
      const display = many ? fixed(r.total, 2) + "×" : pct(r.total, 0);
      return `<button class="source-row" data-row="${pos}" aria-pressed="false" type="button" aria-label="${r.name} · ${r.w.map((v) => pct(v)).join(" / ")}">
      ${many ? `<span class="more-art">${icon("grid")}</span>` : art(pos)}
      <span class="item-name">${r.name}</span><strong>${display}</strong>
    </button>`;
    })
    .join("");
}

export function sampleCards(items, result, toy, rows) {
  const badge = (i) => {
    const pos = rows.findIndex((r) => r.i === i);
    return pos < 0
      ? `<span class="art more-art">${icon("grid")}</span>`
      : art(pos, 48);
  };
  return items
    .map(
      (i, j) => `<div class="chosen" data-item="${i}">
   <span class="badge">${String(j + 1).padStart(2, "0")}</span>${badge(i)}
   <div><strong>${itemName(i, toy)}</strong><span>${pct(result.m[j * result.n + i])}</span></div>
 </div>`,
    )
    .join("");
}

export function inspect(row) {
  if (!row)
    return `<span class="inspect-guide">${icon("info", 15)} ${t("Select a row to see its chance in each position.", "选择左侧商品，查看各位置的展示概率。")}</span>`;
  return `<b>${row.name}</b>${row.w.map((w, j) => `<span><small>0${j + 1}</small> ${pct(w)}</span>`).join("")}`;
}
