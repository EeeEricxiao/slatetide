import {
  bindSegment,
  digits,
  fillRange,
  fixed,
  icon,
  pct,
  q,
  rangeInput,
  segment,
  signed,
  source,
  table,
  t,
} from "./ui.mjs";

const cases = {
  additive: () => t("No interaction", "无干扰"),
  competition: () => t("Competition", "同类竞争"),
  aligned: () => t("Reversal", "方向反转"),
};
const regimes = {
  independent: () => t("Independent", "独立"),
  repeated: () => t("Repeated", "重复展示"),
  shared: () => t("Shared shocks", "共同冲击"),
};

function contrastBars(s, data) {
  const h = data.worlds;
  const u = s.strength / 100;
  const slot = h.additive.slot * 1e4;
  const joint = ((1 - u) * h.additive.joint + u * h.aligned.joint) * 1e4;
  const rows = [
    [t("Slot replay", "位置估计"), slot],
    [t("True joint effect", "整页真值"), joint],
  ];
  q("#strength-number").textContent = s.strength + "%";
  fillRange(q("#strength"), s.strength, s.strength + "%");
  q("#truth-bars").innerHTML =
    `<div class="effect-axis"><span>−20</span><span>0</span><span>+20</span></div>${rows
      .map(
        ([label, v]) => `
 <div class="effect">
  <span>${label}</span>
  <strong>${Math.abs(v) < 0.0001 ? "0.00" : signed(v)}</strong>
  <div class="effect-line"><i class="${v < 0 ? "negative" : ""}" style="width:${Math.abs(v) * 2.5}%;left:${50 + Math.min(v, 0) * 2.5}%"></i></div>
 </div>`,
      )
      .join("")}`;
  q("#direction-result").textContent =
    s.strength === 0
      ? t("Both targets agree.", "两种目标一致。")
      : s.strength === 50
        ? t("Joint gain reaches zero.", "整页增益为零。")
        : joint > 0
          ? t("Slot replay overstates the gain.", "位置估计高估了收益。")
          : t(
              "Slot replay predicts the wrong direction.",
              "位置估计给出了相反的方向。",
            );
  q("#bound-now").textContent = fixed(h.aligned.bound * 1e4 * u);
}

function sensitivity(s, data) {
  const target = data.summary.primary_sensitivity;
  const half = target.coefficient * s.rms;
  const d = target.estimate;
  q("#sigma-number").textContent = fixed(s.rms, 2);
  fillRange(q("#sigma"), s.rms, fixed(s.rms));
  q("#robust-values").innerHTML =
    `<strong>${signed(d - half)}</strong><span>${t("to", "至")}</span><strong>${signed(d + half)}</strong>`;
  q("#sign").textContent =
    d + half >= 0
      ? t("This bound allows a sign change.", "此界限允许方向改变。")
      : t("This bound still excludes zero.", "此界限仍不包含零。");
}

function coverage(s, data) {
  const world = data.worlds[s.world];
  const units = ["slot", "joint"].map((method) =>
    data.performance.find(
      (d) =>
        d.world === s.world && d.regime === s.regime && d.estimator === method,
    ),
  );
  const names = [t("Slot DR", "按位置估计"), t("Joint DR", "按整页估计")];
  q("#coverage-title").textContent =
    `${t("Slot target", "位置目标")} ${signed(world.slot * 1e4)}   ·   ${t("Joint target", "整页目标")} ${signed(world.joint * 1e4)}`;
  const headers = [
    t("Estimator", "估计量"),
    t("Mean", "均值"),
    t("Exact SD", "真实标准差"),
    t("Naive 95%", "独立假设覆盖率"),
    t("Cluster 95%", "分组覆盖率"),
    t("Joint 95%", "整页真值覆盖率"),
  ];
  const stats = units.map((r, i) => [
    names[i],
    signed(r.average * 1e4),
    fixed(r.exact_sd * 1e4),
    pct(r.naive_coverage, 2),
    pct(r.cluster_coverage, 2),
    pct(r.joint_coverage, 2),
  ]);
  q("#coverage-table").innerHTML =
    table(headers, stats, "wide") +
    table(
      [headers[0], ...names],
      headers.slice(1).map((h, i) => [h, ...stats.map((row) => row[i + 1])]),
      "compact",
    );
  const descriptions = {
    independent: t(
      "All 12,288 pages are independent.",
      "12,288 个页面相互独立。",
    ),
    repeated: t(
      "Groups of 16 pages repeat a context and a slate, with independent clicks given those inputs.",
      "每组 16 个页面共享上下文和推荐组合。给定这些输入，点击相互独立。",
    ),
    shared: t(
      "Groups repeat a context and slate. In 20% of groups, the 16 pages also share the same click draw.",
      "每组共享上下文和推荐组合。其中 20% 的组内，16 个页面还共享同一次点击抽样。",
    ),
  };
  q("#regime-note").textContent = descriptions[s.regime];
}
export function renderLimits(s, data) {
  const target = data.summary.primary_sensitivity;
  const h = data.worlds;
  q("main").innerHTML = `
 <div class="headline">
 <div><h1>${t("When neighbors matter", "同页商品互相影响时")}</h1>
 <p>${t("The same per-item click probabilities can support opposite conclusions about a whole slate.", "单个商品的点击概率完全相同，整页更换推荐策略的效果却可能方向相反。")}</p></div>
 </div>
 <div class="paper-grid counterexample">
 <section class="paper dark">
  <div class="caps">${t("Synthetic counterexample", "模拟反例")} · ${h.contexts} × ${h.slates}</div>
  <h2>${t("Same observations, opposite rankings", "相同的位置观测，相反的策略排序")}</h2>
  <p>${t("Move between two known click laws. The mean click probability for every item at every position, given its context under uniform logging, stays fixed.", "在两个已知点击机制之间滑动。均匀随机展示下，给定上下文、位置与商品后的平均点击概率保持不变。")}</p>
  <div id="truth-bars"></div>
  <div class="k-label"><label for="strength">${t("Neighbor effect", "同页影响程度")}</label><output id="strength-number" for="strength"></output></div>
  ${rangeInput("strength", 0, 100, 1, s.strength, t("Neighbor effect", "同页影响程度"))}
  <div class="axis"><span>${t("Independent slots", "无同页影响")}</span><span>${t("Aligned interference", "最大方向干扰")}</span></div>
  <strong id="direction-result" aria-live="polite"></strong>
  <p class="caption">${t("Absolute gap", "绝对差距")} = ${t("bound", "上界")} = <span id="bound-now"></span> ${t("clicks per 10,000", "次点击 / 万次曝光")}</p>
 </section>
 <section class="paper panel">
  <div class="caps">${t("Real log sensitivity", "真实日志敏感性分析")}</div>
  <h2>${t("How much could the estimate move?", "点估计可能偏移多少？")}</h2>
  <p>${t("Start at the neural − pooled slot difference. Assume an ordered, uniform logging law without replacement. Set a hypothetical RMS change in conditional click rates due to neighbors.", "从神经模型与热门度模型的位置估计差值出发。假设日志按顺序均匀且不放回地抽样，设置同页商品引起的条件点击率变化的均方根。")}</p>
  <div class="formula">${signed(target.estimate, 3)} ± ${fixed(target.coefficient, 3)} × σ</div>
  <div class="k-label"><label for="sigma">σ · ${t("clicks per 10k", "每万次曝光的点击次数")}</label><output id="sigma-number" for="sigma"></output></div>
  ${rangeInput("sigma", 0, 3, 0.01, s.rms, t("RMS interaction", "均方根干扰"))}
  <div id="robust-values" aria-live="polite"></div><b id="sign"></b>
  <p class="caption">${t("The point estimate reaches zero at σ ≈", "点估计的偏移范围在 σ 约为")} ${fixed(target.break_even_rms, 3)}${t(". This sensitivity range excludes sampling uncertainty. The 30-minute bootstrap interval already spans zero.", " 时触及零。此范围未考虑抽样不确定性，30 分钟的重采样区间本身已跨过零。")}</p>
  ${source("study/method.md", t("Why this bound holds", "查看上界推导"))}
 </section>
 </div>
 <section class="paper panel sim">
  <h2>${t("Coverage under repeated exposure", "重复曝光下的区间覆盖率")}</h2>
  <p class="caption">${digits(h.trials)} ${t("trials per cell. Intervals target 95% coverage. These are controlled simulations, separate from the field study.", "次独立模拟 / 设置，区间名义覆盖率为 95%。这里使用可控模拟，与真实日志评估分别报告。")}</p>
  <div class="filters">
    <div><span>${t("Click law", "点击机制")}</span>${segment(
      "world",
      t("World", "机制"),
      Object.entries(cases).map(([k, f]) => [k, f()]),
      s.world,
    )}</div>
    <div><span>${t("Sampling scheme", "抽样方式")}</span>${segment(
      "regime",
      t("Scheme", "方式"),
      Object.entries(regimes).map(([k, f]) => [k, f()]),
      s.regime,
    )}</div>
  </div>
  <p id="regime-note"></p>
  <b id="coverage-title"></b>
  <div class="scroll" id="coverage-table"></div>
  <p class="caption">${t("Means and standard deviations are clicks per 10,000. Naive and cluster intervals each target the estimator's own quantity. Joint coverage checks how often the cluster interval covers the true joint effect.", "均值和标准差以每万次曝光的点击次数为单位。独立假设和分组覆盖率以估计量各自的目标为准。整页真值覆盖率检验分组区间覆盖整页真值的频率。")}</p>
 </section>
 <div class="references">${source("study/simulation/performance.csv", t("Simulation data", "模拟数据"))}${source("experiments/simulation.py", t("Simulation code", "模拟代码"))}<a class="source" href="#study">${t("Field study", "实证评估")}${icon("arrow", 16)}</a></div>`;
  q("#strength").oninput = (e) => {
    s.strength = e.target.valueAsNumber;
    contrastBars(s, data);
  };
  q("#sigma").oninput = (e) => {
    s.rms = e.target.valueAsNumber;
    sensitivity(s, data);
  };
  for (const k of ["regime", "world"])
    bindSegment(k, (v) => {
      s[k] = v;
      coverage(s, data);
    });
  contrastBars(s, data);
  sensitivity(s, data);
  coverage(s, data);
}
