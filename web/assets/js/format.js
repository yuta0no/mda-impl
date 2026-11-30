// How numbers and dates are written on the site.

const NO_VALUE = "–";

/** A number to `digits` significant digits: 0.000495, 0.0024, 12.3. Non-finite: ∞ or –. */
export function sig(x, digits = 3) {
  if (x === null || x === undefined || Number.isNaN(x)) return NO_VALUE;
  if (!Number.isFinite(x)) return x > 0 ? "∞" : "−∞";
  if (x === 0) return "0";
  const rounded = Number(x.toPrecision(digits));
  const magnitude = Math.abs(rounded);
  if (magnitude < 1e-6 || magnitude >= 1e6) return rounded.toExponential(digits - 1).replace("e-", "e−");
  return String(rounded);
}

/** A fraction as a percentage: 0.725 is "72.5%". */
export function pct(x, digits = 1) {
  if (x === null || x === undefined || !Number.isFinite(x)) return NO_VALUE;
  return `${(100 * x).toFixed(digits)}%`;
}

/** A difference of fractions in percentage points, signed: 0.333 is "+33.3". */
export function points(x, digits = 1) {
  if (x === null || x === undefined || !Number.isFinite(x)) return NO_VALUE;
  const value = (100 * x).toFixed(digits);
  return x >= 0 ? `+${value}` : value.replace("-", "−");
}

/** A relative error as a percentage to two significant digits: 0.011 is "1.1%", 1.5 is "150%". */
export function relative(x) {
  if (x === null || x === undefined || !Number.isFinite(x)) return NO_VALUE;
  return `${sig(100 * Math.abs(x), 2)}%`;
}

/** The same with its sign: "+1.1%", "−3%". */
export function signedRelative(x) {
  if (x === null || x === undefined || !Number.isFinite(x)) return NO_VALUE;
  return `${x < 0 ? "−" : "+"}${relative(x)}`;
}

/** "lo to hi", each written by `write`. */
export function interval(lo, hi, write = sig) {
  return `${write(lo)} to ${write(hi)}`;
}

/** An estimate with its interval: "0.0024 (0.0012 to 0.0048)". */
export function estimate(value, lo, hi, write = sig) {
  if (lo === null || lo === undefined || hi === null || hi === undefined) return write(value);
  return `${write(value)} (${interval(lo, hi, write)})`;
}

export function count(n) {
  return n === null || n === undefined ? NO_VALUE : n.toLocaleString("en-GB");
}

/** A cost in dollars, to the cent whatever its size, so that a column of costs lines up. */
export function usd(x) {
  if (x === null || x === undefined) return NO_VALUE;
  return `$${x.toFixed(2)}`;
}

/** An ISO 8601 time as a date in UTC: "29 Nov 2026". */
export function date(iso) {
  const time = new Date(iso);
  if (Number.isNaN(time.getTime())) return iso;
  return new Intl.DateTimeFormat("en-GB", { dateStyle: "medium", timeZone: "UTC" }).format(time);
}

/** The same, with the time: "29 Nov 2026, 23:01 UTC". */
export function dateTime(iso) {
  const time = new Date(iso);
  if (Number.isNaN(time.getTime())) return iso;
  const text = new Intl.DateTimeFormat("en-GB", {
    dateStyle: "medium",
    timeStyle: "short",
    timeZone: "UTC",
  }).format(time);
  return `${text} UTC`;
}

/** Budgets as text: "3 to 15" for a run of consecutive ones, else a list. */
export function span(budgets) {
  const b = [...budgets];
  const consecutive = b.length > 2 && b.every((v, i) => i === 0 || v === b[i - 1] + 1);
  return consecutive ? `${b[0]} to ${b[b.length - 1]}` : b.join(", ");
}

export function plural(n, one, many = `${one}s`) {
  return `${count(n)} ${n === 1 ? one : many}`;
}

export const noValue = NO_VALUE;
