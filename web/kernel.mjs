const message = [
  "OK",
  "Expected three positions with at least three candidates",
  "Scores must be finite",
  "Budget, exploration or variates out of range",
  "Unable to resolve active set at double precision",
];

function check(code) {
  if (code !== 0) throw new RangeError(message[code] ?? "Kernel error");
}

function id(which) {
  if (which !== 0 && which !== 1)
    throw new RangeError("Use policy bank 0 or 1");
  return which;
}

/** Each instance owns two reusable C plans. All public results are snapshots. */
export class Kernel {
  static async load(bytes) {
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return new Kernel(instance.exports);
  }

  constructor(exports) {
    this.api = exports;
    this.capacity = exports.capacity();
    this.sizes = [0, 0];
  }

  view(ptr, len) {
    return new Float64Array(this.api.memory.buffer, ptr, len);
  }

  solve(which, score, budget, floor = 0.05) {
    const j = id(which);
    const n = score.length / 3;
    if (!Number.isInteger(n) || n < 3 || n > this.capacity)
      throw new RangeError("Bad catalog size");
    this.sizes[j] = 0;
    this.view(this.api.input(j), score.length).set(score);
    check(this.api.solve(j, n, budget, floor));
    this.sizes[j] = n;
    const [mode, passes, active, divergence, peak, total, objective] =
      this.view(this.api.report(j), 7);
    const m = this.view(this.api.marginals(j), score.length).slice();
    return {
      n,
      m,
      mode,
      passes,
      active,
      divergence,
      peak,
      total,
      objective,
      ess: 1 / (1 + divergence),
      budget,
      floor,
    };
  }

  size(which) {
    const n = this.sizes[id(which)];
    if (!n) throw new Error("Solve before querying");
    return n;
  }

  ratio(which, action) {
    const n = this.size(which);
    if (
      action.length !== 3 ||
      action.some((a) => !Number.isInteger(a) || a < 0 || a >= n)
    )
      throw new RangeError("Invalid action");
    return this.api.ratio(which, ...action);
  }

  sample(which, u) {
    this.size(which);
    if (u.length !== 3) throw new RangeError("Expected three variates");
    const bits = this.api.draw(which, ...u);
    if (bits < 0) throw new RangeError("Invalid draw");
    return [bits & 1023, (bits >>> 10) & 1023, bits >>> 20];
  }

  pullback(which, cotangent) {
    const n = this.size(which);
    if (cotangent.length !== 3 * n)
      throw new RangeError("Invalid derivative shape");
    this.view(this.api.cotangent(), 3 * n).set(cotangent);
    check(this.api.pullback(which));
    return this.view(this.api.gradient(), 3 * n).slice();
  }

  distance2() {
    if (this.size(0) !== this.size(1))
      throw new RangeError("Policy sizes differ");
    const d = this.api.dist2();
    if (!(d >= 0)) throw new Error("Distance calculation failed");
    return d;
  }
}
