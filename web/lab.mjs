import {
  armName,
  bindSegment,
  campaign,
  digits,
  fillRange,
  fixed,
  icon,
  pct,
  q,
  qa,
  rangeInput,
  save,
  segment,
  source,
  t,
} from "./ui.mjs";
import {
  art,
  inspect,
  itemName,
  leaders,
  ranking,
  ribbons,
  sampleCards,
  sourceRows,
} from "./flow.mjs";
import { predict } from "./predict.mjs";

const initial = [
  84, 75, 71, 62, 53, 45, 68, 48, 87, 60, 79, 61, 67, 80, 51, 74, 63, 89,
];
const choices = ["toy", "all", "men", "women"];
const methods = ["neural", "pooled", "additive", "collapsed", "aware"];
const presets = [0, 1, 3, 9, 31];
const baseDraw = [0.18, 0.28, 0.93];
const curveAxis = (b) => Math.log1p(b) / Math.log(32);
const fromAxis = (u) => Math.round(100 * Math.expm1(u * Math.log(32))) / 100;

function resetFields(s) {
  s.levels = [0, 0, 2, 0];
  s.scorer = "neural";
}
export function makeLab() {
  const s = {
    source: "toy",
    budget: 3,
    floor: 0.05,
    matrix: false,
    selected: null,
    inputs: initial.slice(),
    draw: baseDraw.slice(),
  };
  resetFields(s);
  return s;
}

function sourceControls(s, model) {
  if (!model) return "";
  const disabled = ["collapsed", "pooled"].includes(s.scorer);
  return `<div class="profile panel">
   <label><span>${t("Scorer", "打分模型")}</span><select id="scorer">${methods.map((k) => `<option value="${k}" ${k === s.scorer ? "selected" : ""}>${armName(k)}</option>`).join("")}</select></label>
   ${model.levels
     .map(
       (
         n,
         i,
       ) => `<label><span>${t("Field", "字段")} ${i + 1}</span><select data-field="${i}" ${disabled ? "disabled" : ""}>
    ${Array.from({ length: n + 1 }, (_, k) => `<option value="${k}" ${k === s.levels[i] ? "selected" : ""}>${k === 0 ? t("Mean", "均值") : `${"ABCD"[i]}${k}`}</option>`).join("")}
   </select></label>`,
     )
     .join("")}
   <p>${disabled ? t("This scorer is independent of the four profile fields.", "该打分模型无需用户特征。") : t("Try hypothetical levels of four anonymous fields. Mean centers that field at zero.", "可组合四个匿名字段的假设取值。均值表示将该字段中心化为零。")}</p>
 </div>`;
}

function knobs(s) {
  const b = t("Deviation budget", "偏离预算"),
    f = t("Uniform floor", "均匀探索比例");
  return `<aside class="panel knobs">
   <div class="knob-head"><h2>${t("Policy", "策略设置")}</h2><button type="button" class="link" id="reset">${icon("reset", 15)} ${t("Reset", "重置")}</button></div>
   <div class="knob">
    <div class="k-label"><label for="budget">${b} <span>χ²</span></label><output id="budget-number" for="budget"></output></div>
    ${rangeInput("budget", 0, 1000, 1, 0, b)}
    <div class="presets">${presets.map((v) => `<button type="button" data-budget="${v}">${v}</button>`).join("")}</div>
    <p>${t("Higher budgets concentrate exposure on higher scores.", "预算越高，曝光越集中在高分商品上。")}</p>
   </div>
   <div class="knob">
     <div class="k-label"><label for="floor">${f}</label><output id="floor-number" for="floor"></output></div>
     ${rangeInput("floor", 0, 100, 1, 5, f)}
     <p>${t("Share of draws reserved for uniform exploration.", "为所有合法组合保留均匀抽样的机会。")}</p>
   </div>
   <div class="curve">
     <span class="minor" id="curve-label"></span>
     <div class="score-line"><strong id="expected"></strong><span id="gain"></span></div>
     <div id="curve" aria-hidden="true"></div>
     <div class="axis"><span>${t("Uniform", "均匀")}</span><span>${t("Budget", "预算")} 31</span></div>
   </div>
 </aside>`;
}

function mapPanel() {
  return `<section class="map-card" aria-label="${t("Recommendation probabilities", "推荐概率")}">
  <div class="map-head"><h2 id="map-title">${t("Exposure map", "曝光分布")}</h2>
   ${segment(
     "view-mode",
     t("Presentation", "展示模式"),
     [
       ["flow", icon("flow", 16) + t("Flow", "流向")],
       ["matrix", icon("grid", 15) + t("Matrix", "矩阵")],
     ],
     "flow",
     "inverse",
   )}
  </div>
  <div id="flow">
    <div class="flow-labels"><span>${t("Items", "商品")} <b>·</b> ${t("any slot", "任一位置")}</span><span>${t("Sampled slate", "抽样组合")}</span></div>
    <div class="stage">
      <div id="candidates"></div>
      <div id="links"></div>
      <div id="selection" aria-live="polite"></div>
    </div>
  </div>
  <div id="matrix" tabindex="0" role="region" aria-label="${t("Position probabilities", "商品位置概率")}" hidden></div>
  <div class="map-foot"><div id="inspector"></div><button type="button" id="draw" class="mint">${icon("draw")} ${t("Draw again", "重新抽样")}</button></div>
 </section>`;
}

function lower(s) {
  const demo = s.source === "toy";
  return `<div class="lower-head"><h2>${t("Distribution checks", "分布指标")}</h2>
   <div class="actions">
    ${demo ? `<button type="button" class="outline" id="edit-scores">${icon("edit", 16)}${t("Edit scores", "编辑分数")}</button>` : ""}
    <button type="button" class="outline" id="export-policy">${icon("save", 16)}${t("Export CSV", "导出 CSV")}</button>
   </div>
 </div>
 <section class="metric-strip panel">
   <div><span>${t("Slates above floor", "超过保底概率的组合")}</span><strong id="active"></strong></div>
   <div><span>${t("Effective sample fraction", "有效样本比例")}</span><strong id="ess"></strong></div>
   <div><span>${t("Maximum density ratio", "最大概率比")}</span><strong id="peak"></strong></div>
   <div><span>${t("Probability of this draw", "本次组合的抽中概率")}</span><strong id="joint"></strong></div>
 </section>
 <details class="explain">
  <summary>${t("How to read the map and budget", "如何理解流向图和预算")}</summary>
  <p>${t("Choose an item to trace its position probabilities. Band widths are proportional to placement chances, with a common scale at each end. The right edge shows one slate and its individual slot probabilities. The draw probability below uses the full distribution.", "选择商品即可查看在三个位置上的概率。带宽与商品的位置概率成正比，左右两端分别使用统一比例尺。右侧展示一组商品及各位置的边际概率。下方的抽中概率根据整组分布计算。")}</p>
  <p>${t("The first slate uses fixed quantiles (0.18, 0.28, 0.93). Adjusting a slider reuses the same quantiles for comparison. Draw again picks three fresh uniform numbers and samples the slots in order without repeats.", "初始组合使用固定分位数（0.18、0.28、0.93）。调节滑块时保留分位数，方便对比。点击重新抽样会产生三个新的均匀随机数，依次抽取商品且不重复。")}</p>
  <p>${demo ? t("Scores are editable, unitless utilities. The solver maximizes their expected sum over three distinct items. The curve shows the average per position on a log(1 + budget) axis.", "示例分数可编辑，没有单位。求解器在三件商品互不重复的条件下最大化期望总分。曲线以 log(1 + 预算) 为横轴，展示每个位置的平均分。") : t("The fitted model scores every item in predicted clicks per 10,000 impressions. Symbols indicate ranks by appearance probability. The five highest ranks appear individually. The remainder is measured in expected items. The lab does not query future outcomes.", "训练好的模型对全部商品打分，单位为每万次曝光的预测点击数。图标表示展示概率的排名。图中单列前五名，其余商品合并为期望展示件数。演示不会查询测试期的结果。")}</p>
  <p>${t("The budget bounds the mean squared deviation of the joint probability ratio from one under uniform logging. The effective fraction is the reciprocal second moment. It describes overlap and does not account for repeated observations or an unknown logging mechanism.", "预算限制均匀日志下整组概率比相对 1 的均方偏差。有效样本比例是该概率比二阶矩的倒数，衡量两种分布的重叠程度，不能校正重复曝光或未知的日志机制。")} ${source("study/method.md", t("Derivation", "推导"))}</p>
 </details>`;
}

function editor(s, apply) {
  const dialog = document.createElement("dialog");
  dialog.className = "editor";
  dialog.setAttribute("aria-labelledby", "editor-title");
  dialog.innerHTML = `<form>
 <div class="dialog-head"><h2 id="editor-title">${t("Edit item scores", "修改商品分数")}</h2><button class="square" type="button" id="close" aria-label="${t("Close", "关闭")}">${icon("close")}</button></div>
 <p>${t("Enter a score from 0 to 100 for each position. Higher is better.", "为每个位置填写 0 至 100 的分数，数值越高越优先。")}</p>
 <div class="edit-grid">
   <span></span>${[1, 2, 3].map((j) => `<b>${t("Slot", "位置")} ${j}</b>`).join("")}
   ${Array.from({ length: 6 }, (_, i) => {
     const name = itemName(i, true);
     return `<span>${art(i, 24)}${name}</span>${[0, 1, 2].map((j) => `<input name="s${j * 6 + i}" type="number" inputmode="decimal" required min="0" max="100" step="any" value="${s.inputs[j * 6 + i]}" aria-label="${name} ${t("slot", "位置")} ${j + 1}">`).join("")}`;
   }).join("")}
 </div>
 <div class="actions"><button type="button" id="restore" class="link">${t("Restore defaults", "还原示例")}</button><button type="submit" class="primary">${t("Apply scores", "应用分数")} ${icon("arrow", 16)}</button></div>
 </form>`;
  document.body.append(dialog);
  const form = dialog.querySelector("form");
  dialog.querySelector("#close").onclick = () => dialog.close();
  dialog.querySelector("#restore").onclick = () =>
    initial.forEach((v, i) => (form.elements["s" + i].value = v));
  dialog.onclose = () => dialog.remove();
  form.onsubmit = (e) => {
    e.preventDefault();
    s.inputs = initial.map((_, i) => form.elements["s" + i].valueAsNumber);
    dialog.close();
    apply();
  };
  dialog.showModal();
}

function matrix(rows, toy) {
  return `<table class="heat"><thead><tr>
   <th scope="col">${t("Item", "商品")}</th>
   ${[1, 2, 3].map((j) => `<th scope="col">${t("Slot", "位置")} ${j}</th>`).join("")}
   <th scope="col">${t("Any", "总计")}</th>
 </tr></thead><tbody>
 ${rows
   .map(
     (r) => `<tr><th scope="row">${toy ? art(r.i, 24) : ""}${r.name}</th>
   ${r.w.map((v) => `<td style="background-color:rgb(84 180 215/${Math.sqrt(v) * 0.66})">${pct(v, 2)}</td>`).join("")}
   <td>${pct(r.total, 2)}</td></tr>`,
   )
   .join("")}
 </tbody></table>`;
}

function chart(points, b, value) {
  const ys = points.map((p) => p[1]);
  const lo = Math.min(...ys),
    hi = Math.max(...ys);
  const x = (u) => (5 + 230 * u).toFixed(2);
  const y = (v) => (56 - (48 * (v - lo)) / Math.max(hi - lo, 1e-12)).toFixed(2);
  const path = points
    .map(([u, v], i) => `${i ? "L" : "M"}${x(u)} ${y(v)}`)
    .join("");
  const xx = x(curveAxis(b)),
    yy = y(value);
  return `<svg width="100%" height="66" viewBox="0 0 240 66" preserveAspectRatio="none">
   <defs><linearGradient id="shade" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#406bfa" stop-opacity=".24"/><stop offset="1" stop-color="#406bfa" stop-opacity=".015"/></linearGradient></defs>
   <path d="M5 8H235M5 32H235M5 56H235" stroke="#d9deea" fill="none" stroke-dasharray="2 4"/>
   <path d="${path}V61H5Z" fill="url(#shade)"/>
   <path d="${path}" fill="none" stroke="#2e56dc" stroke-width="2.3" stroke-linejoin="round"/>
   <path d="M${xx} ${yy}V61" stroke="#2e56dc" stroke-dasharray="3 2"/>
   <circle cx="${xx}" cy="${yy}" r="4.3" fill="#234cd9" stroke="white" stroke-width="2"/>
 </svg>`;
}

function exportPolicy(s, rows, scores) {
  const header =
    "catalog,scorer,budget,floor,item,score1,score2,score3,prob1,prob2,prob3,appearance,field1,field2,field3,field4";
  const lines = rows.map((r) =>
    [
      s.source,
      s.source === "toy" ? "editable" : s.scorer,
      s.budget,
      s.floor,
      r.i,
      ...[0, 1, 2].map((j) => scores[j * rows.length + r.i]),
      ...r.w,
      r.total,
      ...(s.source === "toy" || ["pooled", "collapsed"].includes(s.scorer)
        ? ["", "", "", ""]
        : s.levels),
    ].join(","),
  );
  save("slatetide-" + s.source + ".csv", [header, ...lines, ""].join("\n"));
}

export function renderLab(s, kernel, data) {
  const model = data.models[s.source];
  const toy = !model;
  const root = q("main");
  root.innerHTML = `<div class="headline">
  <div><h1>${t("Build a slate", "推荐组合实验室")}</h1>
    <p>${t("Choose three different items. See how a budget changes their odds.", "从候选商品中选出三件，观察预算如何改变每件商品的展示概率。")}</p>
  </div>
  ${segment(
    "catalog",
    t("Catalog", "候选集"),
    choices.map((c) => [
      c,
      `${campaign(c)} <small>${data.models[c]?.items ?? 6}</small>`,
    ]),
    s.source,
    "catalog",
  )}
 </div>
 ${sourceControls(s, model)}
 <div class="workspace">${knobs(s)}${mapPanel()}</div>${lower(s)}`;
  let score, result, entries, rows, points;
  const redraw = () => renderLab(s, kernel, data);
  bindSegment("catalog", (v) => {
    s.source = v;
    s.selected = null;
    s.draw = baseDraw.slice();
    resetFields(s);
    redraw();
  });
  q("#reset").onclick = () => {
    const active = s.source;
    Object.assign(s, makeLab(), { source: active });
    redraw();
    q("#reset").focus({ preventScroll: true });
  };
  if (model) {
    q("#scorer").onchange = (e) => {
      s.scorer = e.target.value;
      s.selected = null;
      redraw();
      q("#scorer").focus({ preventScroll: true });
    };
    qa("[data-field]").forEach(
      (el) =>
        (el.onchange = () => {
          s.levels[+el.dataset.field] = +el.value;
          s.selected = null;
          prepare();
        }),
    );
  } else {
    q("#edit-scores").onclick = () => editor(s, prepare);
  }
  q("#export-policy").onclick = () => exportPolicy(s, entries, score);
  q("#budget").oninput = (e) => {
    s.budget = fromAxis(e.target.valueAsNumber / 1000);
    compute(false);
  };
  qa("[data-budget]").forEach(
    (el) =>
      (el.onclick = () => {
        s.budget = +el.dataset.budget;
        compute(true);
      }),
  );
  q("#floor").oninput = (e) => {
    s.floor = e.target.valueAsNumber / 100;
    prepare();
  };
  q("#draw").onclick = () => {
    s.draw = [Math.random(), Math.random(), Math.random()];
    draw();
  };
  bindSegment("view-mode", (v) => {
    s.matrix = v === "matrix";
    display();
  });
  function prepare() {
    score = toy
      ? Float64Array.from(s.inputs)
      : predict(model, s.levels, s.scorer).map((x) => x * 10000);
    points = Array.from({ length: 21 }, (_, i) => {
      const u = i / 20;
      return [
        u,
        kernel.solve(1, score, Math.expm1(u * Math.log(32)), s.floor)
          .objective / 3,
      ];
    });
    compute(true);
  }
  function draw() {
    const selected = kernel.sample(0, s.draw);
    q("#selection").innerHTML = sampleCards(selected, result, toy, rows);
    const probability = kernel.ratio(0, selected) / result.total;
    q("#joint").textContent = pct(
      probability,
      probability < 0.0001 ? 6 : probability < 0.01 ? 4 : 2,
    );
  }
  function trace(i) {
    if (s.matrix) return;
    qa("[data-band],[data-port]").forEach((el) => {
      const selected = Number(el.dataset.band ?? el.dataset.port) === i;
      el.classList.toggle("dim", i !== null && !selected);
      el.classList.toggle("hot", i !== null && selected);
    });
    qa("[data-row]").forEach((el) => {
      el.classList.toggle("marked", i === Number(el.dataset.row));
      el.setAttribute(
        "aria-pressed",
        String(s.selected === Number(el.dataset.row)),
      );
    });
    q("#inspector").innerHTML = inspect(rows[i]);
  }
  function plot() {
    q("#candidates").innerHTML = sourceRows(rows);
    q("#links").innerHTML = ribbons(rows);
    qa("[data-row]").forEach((el) => {
      const i = Number(el.dataset.row);
      el.onmouseenter = () => trace(i);
      el.onmouseleave = () => trace(s.selected);
      el.onfocus = () => trace(i);
      el.onblur = () => trace(s.selected);
      el.onclick = () => {
        s.selected = s.selected === i ? null : i;
        trace(s.selected);
      };
      el.onkeydown = (e) => {
        if (e.key === "Escape") {
          s.selected = null;
          trace(null);
        }
      };
    });
    trace(s.selected);
  }
  function display() {
    q("#flow").hidden = s.matrix;
    q("#matrix").hidden = !s.matrix;
    q("#draw").hidden = s.matrix;
    q("#map-title").textContent = s.matrix
      ? t("Exposure matrix", "曝光矩阵")
      : t("Exposure map", "曝光分布");
    qa("#view-mode button").forEach((el) =>
      el.setAttribute(
        "aria-pressed",
        String((el.dataset.value === "matrix") === s.matrix),
      ),
    );
    if (s.matrix) {
      q("#matrix").innerHTML = matrix(entries, toy);
      q("#inspector").innerHTML =
        `<span>${t("Each slot sums to 100% before rounding. Rows sum to appearance chances.", "每列在舍入前合计为 100%，每行之和为商品的总展示概率。")}</span>`;
    } else plot();
  }
  function compute(snap) {
    result = kernel.solve(0, score, s.budget, s.floor);
    entries = ranking(result, toy);
    const previous = rows?.[s.selected]?.i;
    rows = leaders(entries);
    if (previous !== undefined) {
      const position = rows.findIndex((row) => row.i === previous);
      s.selected = position < 0 ? null : position;
    }
    q("#budget-number").textContent = String(s.budget);
    q("#floor-number").textContent = pct(s.floor, 0);
    fillRange(
      q("#budget"),
      snap ? Math.round(1000 * curveAxis(s.budget)) : undefined,
      String(s.budget),
    );
    fillRange(q("#floor"), s.floor * 100, pct(s.floor, 0));
    qa("[data-budget]").forEach((el) =>
      el.setAttribute("aria-pressed", String(+el.dataset.budget === s.budget)),
    );
    q("#ess").textContent = pct(result.ess);
    q("#peak").textContent = fixed(result.peak, 2) + "×";
    q("#active").innerHTML =
      `${digits(s.floor === 1 ? 0 : result.active)} <small>/ ${digits(result.total)}</small>`;
    const value = result.objective / 3;
    q("#curve-label").textContent = toy
      ? t("Expected score per slot", "每个位置的期望分数")
      : t("Predicted clicks / 10k", "每万次曝光预测点击");
    q("#expected").textContent = fixed(value, 1);
    q("#gain").textContent =
      "+" +
      fixed(Math.max(0, value - points[0][1]), 1) +
      " " +
      t("vs random", "相对随机");
    const p = [...points, [curveAxis(s.budget), value]].sort(
      (a, b) => a[0] - b[0],
    );
    q("#curve").innerHTML = chart(p, s.budget, value);
    draw();
    display();
  }
  prepare();
}
