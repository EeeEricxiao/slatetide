import {
  armName,
  bindSegment,
  campaign,
  digits,
  fixed,
  icon,
  pct,
  q,
  save,
  segment,
  signed,
  source,
  table,
  t,
} from "./ui.mjs";

const models = ["pooled", "additive", "neural", "collapsed", "aware", "gibbs"];
const campaigns = ["all", "men", "women"];
const neural = (s) => s.reference === "neural";
const ci = (r) => `[${signed(r.low)}, ${signed(r.high)}]`;

function estimates(s, data) {
  const k = (a) => `${a}@${s.budget}`;
  const name = (a) =>
    neural(s) ? k("neural") + "-" + k(a) : k(a) + "-uniform";
  const rows = data.contrasts.filter(
    (r) => r.population === "rows" && r.minutes === s.minutes,
  );
  return models
    .filter((a) => !neural(s) || a !== "neural")
    .map((a) => ({
      key: a,
      ...rows.find((r) => r.contrast === name(a)),
    }));
}

function forest(s, rows) {
  const limit = Math.max(
    1,
    Math.ceil(
      Math.max(...rows.flatMap((d) => [Math.abs(d.high), Math.abs(d.low)])),
    ),
  );
  const x = (v) => pct((1 + v / limit) * 0.5, 5);
  return `<div class="forest" role="group" aria-label="${t("Paired estimates", "配对估计")}">
 <div class="forest-line head"><span>${neural(s) ? t("Neural minus", "神经模型减去") : t("Versus uniform", "相对随机")}</span>
 <div class="forest-axis"><span>−${limit}</span><span>0</span><span>+${limit}</span></div>
 <span>${t("Difference and 95% range", "差值与 95% 区间")}</span></div>
 ${rows
   .map(
     (
       r,
     ) => `<div class="forest-line ${neural(s) && r.key === "pooled" ? "flag" : ""}">
    <b>${armName(r.key)}</b>
    <div class="track" aria-hidden="true">
      <div class="whisker" style="left:${x(r.low)};right:${x(-r.high)}"></div><i style="left:${x(r.estimate)}"></i>
    </div>
    <span><strong>${signed(r.estimate)}</strong><small>${ci(r)}</small></span>
 </div>`,
   )
   .join("")}</div>`;
}

function policyTable(s, data) {
  const rows = ["uniform", ...models].map((a) => {
    const label = a === "uniform" ? a : `${a}@${s.budget}`;
    const d = data.policies.find(
      (v) =>
        v.arm === label && v.campaign === "macro" && v.population === "rows",
    );
    return [
      armName(a),
      fixed(d.dr),
      fixed(d.ips),
      fixed(d.snips),
      fixed(d.dm),
      pct(d.ess_fraction),
      fixed(d.peak) + "×",
    ];
  });
  return table(
    [
      t("Scorer", "模型"),
      "DR",
      "IPS",
      "SNIPS",
      "DM",
      t("Slot ESS", "位置 ESS"),
      t("Peak", "最大比值"),
    ],
    rows,
  );
}

function paint(s, data) {
  const rows = estimates(s, data);
  q("#comparison-title").textContent = neural(s)
    ? t(
        "Does the neural scorer improve on its controls?",
        "神经模型与对照模型的差距",
      )
    : t("Lift over uniform exposure", "相对均匀随机展示的提升");
  q("#direction").textContent = neural(s)
    ? t(
        "Positive values favor the neural policy. Gibbs uses the same neural scores.",
        "正值有利于神经策略。Gibbs 对照使用相同的神经打分。",
      )
    : t(
        "Positive values favor the candidate. All models use the selected budget.",
        "正值有利于候选模型。所有模型使用相同的预算。",
      );
  q("#forest").innerHTML = forest(s, rows);
  q("#estimate-table").innerHTML = policyTable(s, data);
  q("#campaign-table").innerHTML = table(
    [
      neural(s)
        ? t("Neural minus", "神经模型减去")
        : t("Versus uniform", "相对随机"),
      ...campaigns.map(campaign),
    ],
    rows.map((r) => [armName(r.key), ...campaigns.map((c) => signed(r[c]))]),
  );
  q("#band-hint").textContent =
    `${(48 * 60) / s.minutes} ${t("time blocks", "个时间块")} · ${digits(data.summary.draws)} ${t("paired resamples", "次配对重采样")}`;
  q("#group-block").textContent = t(
    `${s.minutes}-minute blocks, budget 3`,
    `${s.minutes} 分钟分块，固定预算 3`,
  );
}

function links(s, data) {
  const selected = data.linkage.filter((r) => r.window_ms === s.window);
  const pages = selected.reduce((a, r) => a + r.pages, 0);
  const clicks = selected.reduce((a, r) => a + r.clicks, 0);
  const rowShare = (3 * pages) / data.summary.rows,
    clickShare = clicks / data.summary.clicks;
  const label = t("Kept", "保留");
  const bar = (v, caption, kind) =>
    `<div class="retention ${kind}"><div>${caption}<strong>${pct(v, 2)}</strong></div><div class="meter"><i style="width:${pct(v, 4)}"></i></div></div>`;
  q("#retention").innerHTML =
    bar(rowShare, t("Display rows retained", "保留的曝光"), "") +
    bar(clickShare, t("Clicks retained", "保留的点击"), "coral");
  q("#linkage-table").innerHTML = table(
    [
      t("Campaign", "活动"),
      t("Triples", "组合数"),
      t("Repeat", "相邻重复"),
      label,
      t("Dropped", "排除"),
    ],
    selected.map((r) => [
      campaign(r.campaign),
      digits(r.pages),
      pct(r.lag_one),
      fixed(r.kept_click_rate, 1),
      fixed(r.dropped_click_rate, 1),
    ]),
  );
  const pop = `links-${s.window}`;
  const effects = data.contrasts.filter(
    (r) => r.population === pop && r.minutes === s.minutes,
  );
  const names = [
    "neural/slot-pooled/slot",
    "neural/joint-pooled/joint",
    "primary-shift",
  ];
  q("#link-estimates").innerHTML = table(
    [
      t("Neural − pooled", "神经模型 − 热门度"),
      t("Difference", "差值"),
      t("95% range", "95% 区间"),
    ],
    [
      t("Slot DR", "按位置"),
      t("Joint DR", "按整页"),
      t("Joint − slot", "整页 − 位置"),
    ].map((name, i) => {
      const row = effects.find((r) => r.contrast === names[i]);
      return [name, signed(row.estimate), ci(row)];
    }),
  );
}

export function renderStudy(s, data) {
  const d = data.summary;
  const metric = d.primary.find((r) => r.minutes === 30);
  q("main").innerHTML = `<div class="headline">
  <div><h1>${t("A two-day holdout", "两天留出评估")}</h1>
   <p>${t("ZOZOTOWN · Random arm", "ZOZOTOWN · 随机展示组")} · ${digits(d.rows)} ${t("displays", "次曝光")} · ${digits(d.clicks)} ${t("clicks", "次点击")} · ${t("29–30 Nov 2019", "2019 年 11 月 29–30 日")}</p>
  </div>
  <button id="download-contrasts" type="button" class="outline">${icon("save", 16)}${t("All contrasts", "导出所有对照")} · CSV</button>
 </div>
 <div class="finding"><div><span class="caps">${t("Primary comparison", "预设主比较")}</span><h2>${t("Neural vs pooled", "神经模型与热门度模型")}</h2></div>
  <div class="readout"><strong>${signed(metric.estimate)}</strong><span>${ci(metric)}</span></div>
  <p>${t("The difference is unresolved. At budget 3 the 30-minute block interval spans zero. Units are clicks per 10,000 displays.", "差异没有定论。预算为 3 时，按 30 分钟分块得到的区间跨过零。单位为每万次曝光的点击次数。")}</p>
 </div>
 <section class="panel paper">
  <div class="filters">
   <div><span>${t("Comparison", "比较方式")}</span>${segment(
     "reference",
     t("Comparison", "比较方式"),
     [
       ["neural", t("Neural − other", "神经 − 其他")],
       ["uniform", t("Model − uniform", "模型 − 随机")],
     ],
     s.reference,
   )}</div>
   <div><span>${t("Joint budget", "联合预算")}</span>${segment(
     "study-budget",
     t("Budget", "联合预算"),
     [0.25, 1, 3, 9, 31].map((b) => [b, b]),
     s.budget,
   )}</div>
   <div><span>${t("Time blocks", "分块时长")}</span>${segment(
     "blocks",
     t("Time", "分块时长"),
     [5, 30, 120].map((b) => [b, b + t(" min", " 分")]),
     s.minutes,
   )}</div>
  </div>
  <div class="row-head"><h2 id="comparison-title"></h2><span class="minor" id="band-hint"></span></div>
  <p class="caption" id="direction"></p>
  <div id="forest"></div>
  <p class="caption">${t("Doubly robust slot estimates per 10,000 displays, averaged equally across campaigns. The intervals describe time resampling within these two days. They omit training uncertainty and longer time scales. Comparisons beyond the primary one are descriptive.", "每万次曝光的双重稳健位置估计，三项活动等权。区间反映这两天内的时间重采样波动，未覆盖训练不确定性与更长周期。主比较以外的结果仅供描述。")}</p>
  <details class="inline-details"><summary>${t("Campaign breakdown", "分活动查看")}</summary><div class="scroll" id="campaign-table"></div></details>
  <details class="inline-details"><summary>${t("Estimator and overlap diagnostics", "估计量与重叠诊断")}</summary><div class="scroll" id="estimate-table"></div>
   <p class="caption">${t("DR uses the frozen neural click model. IPS weights observed clicks. SNIPS normalizes weights and DM uses model predictions alone. Here the effective fraction and peak refer to logged slot weights.", "DR 使用锁定的神经点击模型，IPS 对实际点击加权，SNIPS 归一化权重，DM 只使用模型预测。此处有效样本比例和峰值按位置权重计算。")}</p>
  </details>
 </section>
 <div class="lower-head"><h2>${t("Can we reconstruct a page?", "能否还原整页？")}</h2>
  ${segment(
    "window",
    t("Gap", "时间间隔"),
    [10, 50, 100, 500].map((w) => [w, w + " ms"]),
    s.window,
  )}
 </div>
 <div class="paper-grid">
  <section class="panel paper">
   <h2>${t("Selection by linkage", "拼页的选择偏差")}</h2>
   <p class="caption">${t("There is no page ID. Chain rows with matching features under the chosen gap. Keep only three distinct items, one per slot.", "日志里没有页面 ID。按完整特征匹配并按相邻时间间隔连接，只保留三件商品互异、每个位置恰好一条记录的组合。")}</p>
   <div id="retention"></div><div id="linkage-table" class="scroll"></div>
   <p class="caption">${t("Repeat is the fraction of consecutive reconstructed triples that match. Kept and dropped are observed click rates per 10,000 rows.", "相邻重复指连续两个推断组合完全相同的比例。保留与排除两列分别是对应记录中每万次曝光的实际点击次数。")}</p>
  </section>
  <section class="panel paper">
   <h2>${t("Same rows, different targets", "同一批记录，两种目标")}</h2>
   <p class="caption" id="group-block"></p>
   <div id="link-estimates" class="scroll"></div>
   <p>${t("Slot replay keeps the other items under the logger's conditional distribution. Joint replay replaces the entire slate and assumes uniform ordered triples without replacement. Only the slot propensities are supplied.", "按位置评估时，其他位置仍遵循日志策略的条件分布。按整组评估时替换全部商品，假设原策略均匀且不放回地抽取三件商品。数据仅提供位置概率。")}</p>
   <a class="source" href="#limits">${t("Explore the counterexample", "查看可调节的反例")} ${icon("arrow", 16)}</a>
  </section>
 </div>
 <div class="references">${source("study/design.md", t("Locked design", "锁定方案"))}${source("study/lock.md", t("Model selection", "模型选择"))}${source("study/oracle.json", t("Independent replay", "独立复核"))}</div>`;
  bindSegment("window", (v) => {
    s.window = Number(v);
    links(s, data);
  });
  for (const [key, id] of [
    ["minutes", "blocks"],
    ["budget", "study-budget"],
    ["reference", "reference"],
  ]) {
    bindSegment(id, (v) => {
      s[key] = key === "reference" ? v : Number(v);
      paint(s, data);
      links(s, data);
    });
  }
  q("#download-contrasts").onclick = () => {
    const header = Object.keys(data.contrasts[0]);
    save(
      "slatetide-contrasts.csv",
      [
        header.join(","),
        ...data.contrasts.map((r) => header.map((k) => r[k]).join(",")),
        "",
      ].join("\n"),
    );
  };
  paint(s, data);
  links(s, data);
}
