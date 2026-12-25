export function scoreSeries(count: number, shock: number): number {
  "use gpu";
  let acc = 0;
  for (let i = 0; i < count; i++) {
    const x = i * 0.001 + shock;
    const s = Math.sin(x);
    const c = Math.cos(x);
    const v = s * shock + c * 1.25;
    acc = acc + v * 0.5;
  }
  return acc;
}

export function scoreSeriesJs(count: number, shock: number): number {
  let acc = 0;
  for (let i = 0; i < count; i++) {
    const x = i * 0.001 + shock;
    const s = Math.sin(x);
    const c = Math.cos(x);
    const v = s * shock + c * 1.25;
    acc = acc + v * 0.5;
  }
  return acc;
}

export function scoreBatch(
  price: Float32Array,
  qty: Float32Array,
  beta: Float32Array,
  out: Float32Array,
  shock: number,
  count: number
): number {
  "use gpu";
  let total = 0;
  for (let i = 0; i < count; i++) {
    const p = price[i];
    const q = qty[i];
    const b = beta[i];
    const s1 = Math.sin(b * shock);
    const c1 = Math.cos(b * shock);
    const adj = p * shock + b * 1.25;
    const r1 = adj * q + s1 * p;
    const h1 = r1 * 0.92 + c1 * q;
    out[i] = h1;
    total = total + h1;
  }
  return total;
}

export function scoreBatchJs(
  price: Float32Array,
  qty: Float32Array,
  beta: Float32Array,
  out: Float32Array,
  shock: number,
  count: number
): number {
  let total = 0;
  for (let i = 0; i < count; i++) {
    const p = price[i];
    const q = qty[i];
    const b = beta[i];
    const s1 = Math.sin(b * shock);
    const c1 = Math.cos(b * shock);
    const adj = p * shock + b * 1.25;
    const r1 = adj * q + s1 * p;
    const h1 = r1 * 0.92 + c1 * q;
    out[i] = h1;
    total = total + h1;
  }
  return total;
}

export function fmaBatch(
  a: Float32Array,
  b: Float32Array,
  c: Float32Array,
  out: Float32Array,
  scale: number,
  count: number
): number {
  "use gpu";
  let sum = 0;
  for (let i = 0; i < count; i++) {
    const x = a[i];
    const y = b[i];
    const z = c[i];
    const v1 = x * scale + y;
    const v2 = v1 * z + x;
    const v3 = v2 * 0.95 - y * 0.25;
    out[i] = v3;
    sum = sum + v3;
  }
  return sum;
}

export function fmaBatchJs(
  a: Float32Array,
  b: Float32Array,
  c: Float32Array,
  out: Float32Array,
  scale: number,
  count: number
): number {
  let sum = 0;
  for (let i = 0; i < count; i++) {
    const x = a[i];
    const y = b[i];
    const z = c[i];
    const v1 = x * scale + y;
    const v2 = v1 * z + x;
    const v3 = v2 * 0.95 - y * 0.25;
    out[i] = v3;
    sum = sum + v3;
  }
  return sum;
}
