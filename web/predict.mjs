/** Centering and all five deployed scorers in binary64. */
export function profile(model, levels) {
  if (levels.length !== model.levels.length)
    throw new RangeError("Expected four fields");
  const x = new Float64Array(model.frequency.length);
  let offset = 0;
  for (const [field, n] of model.levels.entries()) {
    const id = levels[field];
    if (!Number.isInteger(id) || id < 0 || id > n)
      throw new RangeError("Unknown level");
    if (id !== 0) {
      for (let k = 0; k < n; k++)
        x[offset + k] = (k + 1 === id ? 1 : 0) - model.frequency[offset + k];
    }
    offset += n;
  }
  return x;
}

function project(x, w, n) {
  const out = new Float64Array(n);
  for (let i = 0; i < x.length; i++) {
    if (x[i] === 0) continue;
    const start = i * n;
    for (let j = 0; j < n; j++) out[j] += w[start + j] * x[i];
  }
  return out;
}

export function predict(model, levels, scorer = "neural") {
  const x = profile(model, levels);
  if (scorer === "pooled" || scorer === "collapsed")
    return Float64Array.from(model[scorer]);
  if (!["neural", "aware", "additive"].includes(scorer))
    throw new RangeError("Unknown scorer");
  const params = model[scorer],
    n = model.items;
  const result = new Float64Array(3 * n);
  const count = params.bias.length;
  for (let r = 0; r < count; r++) {
    let code = x;
    if (params.encoder) {
      code = project(x, params.encoder[r], params.rank);
      const gate = project(x, params.gate[r], params.rank);
      for (let t = 0; t < code.length; t++)
        code[t] = Math.tanh(code[t]) * (1 + Math.tanh(gate[t]));
    }
    const pref = project(code, params.items[r], n);
    const center = pref.reduce((v, term) => v + term, 0) / n;
    const bias = project(x, params.bias[r], 1)[0];
    for (let j = 0; j < 3 * n; j++) {
      const p = model.pooled[j];
      const z = Math.log(p) - Math.log1p(-p) + pref[j % n] + bias - center;
      result[j] += 1 / (1 + Math.exp(-z)) / count;
    }
  }
  return result;
}
