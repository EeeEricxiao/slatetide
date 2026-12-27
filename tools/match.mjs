import assert from "node:assert/strict";
import fs from "node:fs";
import { Kernel } from "../web/kernel.mjs";
import { predict } from "../web/predict.mjs";

const binary = fs.readFileSync(process.argv[2]);
assert.deepEqual(
  WebAssembly.Module.imports(new WebAssembly.Module(binary)),
  [],
);
const kernel = await Kernel.load(binary);
const { pairs, predictions, models } = JSON.parse(fs.readFileSync(0, "utf-8"));
const maxima = {};
let draws = 0;

function near(metric, value, reference, tolerance) {
  const d = Math.abs(value - reference);
  assert.ok(d <= tolerance, [metric, value, reference, tolerance].join(" "));
  maxima[metric] = Math.max(maxima[metric] ?? 0, d);
}

function verify(id, test, scores = test.scores) {
  const result = kernel.solve(id, scores, test.budget, test.floor);
  const [passes, active, divergence, peak, objective] = test.stats;
  assert.equal(result.passes, passes);
  assert.equal(result.active, active);
  near("chi2", result.divergence, divergence, 1e-8);
  near("peak", result.peak, peak, 1e-8);
  near("objective", result.objective, objective, 1e-12);
  result.m.forEach((v, i) => near("marginal", v, test.m[i], 1e-11));
  const grad = kernel.pullback(id, test.h);
  grad.forEach((v, i) => near("gradient", v, test.gradient[i], 1e-8));
  for (let i = 0; i < test.actions.length; i++) {
    const action = kernel.sample(id, test.uniforms[i]);
    assert.deepEqual(action, test.actions[i]);
    near("ratio", kernel.ratio(id, action), test.ratio[i], 1e-8);
    draws++;
  }
}

assert.throws(() => kernel.sample(0, [0, 0, 0]));
assert.throws(() => kernel.solve(0, [0, 0, 0], 0));
assert.throws(() =>
  kernel.solve(0, new Float64Array(3 * kernel.capacity + 3), 0),
);
assert.throws(() => kernel.solve(0, new Float64Array(12), -1));
assert.throws(() => kernel.solve(0, new Float64Array(12).fill(NaN), 0));
for (const [a, b, d] of pairs) {
  verify(0, a);
  verify(1, b);
  near("distance2", kernel.distance2(), d, 1e-8);
}
for (const [name, levels, label, test] of predictions) {
  const scores = predict(models[name], levels, label);
  scores.forEach((v, i) =>
    near("neural_or_baseline", v, test.scores[i], 1e-14),
  );
  verify(0, test, scores);
}
const cap = kernel.capacity;
kernel.solve(0, new Float64Array(3 * cap), 0.0);
const last = 1 - Number.EPSILON;
assert.deepEqual(kernel.sample(0, [last, last, last]), [
  cap - 1,
  cap - 2,
  cap - 3,
]);
assert.throws(() => kernel.sample(0, [0, 1, 0]));
assert.throws(() => kernel.distance2());
assert.throws(() => kernel.pullback(0, []));
assert.equal(kernel.ratio(0, [0, 1, 0]), 0);
console.log(
  JSON.stringify({
    pairs: pairs.length,
    network_cases: predictions.length,
    draws,
    max_abs: maxima,
  }),
);
