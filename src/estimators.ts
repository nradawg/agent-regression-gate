import { GateError } from './types.js';

/**
 * Per-task estimators, and the clustering diagnostics that show what an
 * attempt-level test would have been counting.
 */

/** Signature shared by `passAtK` and `passHatK` so callers can pass either. */
export type Estimator = (attempts: number, successes: number, k: number) => number;

function guard(n: number, c: number, k: number): void {
  if (!Number.isInteger(n) || !Number.isInteger(c) || !Number.isInteger(k)) {
    throw new GateError(
      `Estimators take integer counts, but got attempts=${n}, successes=${c}, k=${k}. ` +
        `Fractional counts usually mean a rate was passed where a count belongs, which would ` +
        `silently produce a plausible-looking number. Pass the raw attempt and success counts.`,
      'badConfig',
    );
  }
  if (k < 1 || c < 0 || c > n || n < k) {
    throw new GateError(
      `Cannot estimate at k=${k} from ${c} successes in ${n} attempts. ` +
        `The estimator draws k of the n attempts you actually ran, so it needs 1 <= k <= n and ` +
        `0 <= successes <= attempts. Run at least k attempts of every task, or lower k.`,
      'insufficientAttempts',
    );
  }
}

/**
 * P(at least one success) when k attempts are drawn from the n you ran.
 *
 * The unbiased estimator, 1 - C(n-c, k) / C(n, k), rather than the plug-in
 * 1 - (1 - c/n)^k. The plug-in is biased upward whenever c/n is itself noisy,
 * which at five or ten repeats it always is, and the bias runs in the
 * flattering direction: a task that passed 1 of 10 times reads as pass@5 of
 * 0.41 under the plug-in and 0.50 under this one, and the gap widens exactly
 * where the estimate matters.
 *
 * Evaluated as a falling product so nothing overflows at large n.
 */
export const passAtK: Estimator = (n, c, k) => {
  guard(n, c, k);
  let product = 1;
  for (let i = 0; i < k; i++) {
    const failuresLeft = n - c - i;
    if (failuresLeft <= 0) return 1; // fewer than k failures exist, so some draw must succeed
    product *= failuresLeft / (n - i);
  }
  return 1 - product;
};

/**
 * P(all k succeed) when k attempts are drawn from the n you ran: C(c, k) / C(n, k).
 *
 * This is the number a per-request SLA lives on. It is not 1 - pass@k, it is
 * not derivable from pass@k, and it can fall while pass@k rises.
 */
export const passHatK: Estimator = (n, c, k) => {
  guard(n, c, k);
  let product = 1;
  for (let i = 0; i < k; i++) {
    const successesLeft = c - i;
    if (successesLeft <= 0) return 0; // fewer than k successes exist
    product *= successesLeft / (n - i);
  }
  return product;
};

export interface Cluster {
  n: number;
  c: number;
}

export interface ClusterStats {
  intraClusterCorrelation: number;
  meanClusterSize: number;
  designEffect: number;
  effectiveSampleSize: number;
}

/**
 * One-way ANOVA estimate of the intra-cluster correlation over binary
 * outcomes, with (task, arm) as the cluster.
 *
 * This exists to put a number on the assumption an attempt-level test makes.
 * If repeats of a task are perfectly correlated — the task is either doable or
 * it is not — then ICC is 1, the design effect equals the cluster size, and
 * 800 attempts carry the information of 80. Reporting that alongside the
 * naive p-value is the difference between a suspicious result and a reader
 * who can see why it is suspicious.
 */
export function clusterStats(clusters: readonly Cluster[]): ClusterStats {
  const m = clusters.length;
  const total = clusters.reduce((s, x) => s + x.n, 0);
  if (m < 2 || total <= m) {
    return {
      intraClusterCorrelation: 0,
      meanClusterSize: m === 0 ? 0 : total / m,
      designEffect: 1,
      effectiveSampleSize: total,
    };
  }

  const grandMean = clusters.reduce((s, x) => s + x.c, 0) / total;
  let between = 0;
  let within = 0;
  let sumSquaredSizes = 0;
  for (const { n, c } of clusters) {
    const mean = c / n;
    between += n * (mean - grandMean) ** 2;
    // Sum of squared deviations inside a binary cluster collapses to c(n-c)/n.
    within += (c * (n - c)) / n;
    sumSquaredSizes += n * n;
  }
  const msBetween = between / (m - 1);
  const msWithin = within / (total - m);
  // Unequal cluster sizes need this adjusted size, not the plain mean; using
  // the plain mean inflates the design effect whenever one task was retried
  // more than the others.
  const adjustedSize = (total - sumSquaredSizes / total) / (m - 1);

  let icc: number;
  if (msWithin === 0) {
    // Every cluster is internally constant. Repeats carry zero extra
    // information, which is ICC = 1, not the 0/0 the formula would produce.
    icc = msBetween > 0 ? 1 : 0;
  } else {
    const denominator = msBetween + (adjustedSize - 1) * msWithin;
    icc = denominator === 0 ? 0 : (msBetween - msWithin) / denominator;
  }
  icc = Math.min(1, Math.max(0, icc));

  const designEffect = Math.max(1, 1 + (adjustedSize - 1) * icc);
  return {
    intraClusterCorrelation: icc,
    meanClusterSize: adjustedSize,
    designEffect,
    effectiveSampleSize: total / designEffect,
  };
}

/** Abramowitz and Stegun 7.1.26, accurate to about 1.5e-7, which is far past what a p-value needs. */
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const z = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * z);
  const poly =
    t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return sign * (1 - poly * Math.exp(-z * z));
}

export function normalCdf(x: number): number {
  return 0.5 * (1 + erf(x / Math.SQRT2));
}

/**
 * The two-proportion z-test over pooled attempts. This is the wrong test, and
 * it is exported so the report can say by how much.
 *
 * It assumes every attempt is an independent Bernoulli draw. Ten repeats of
 * one task are not: the task's difficulty is common to all ten, so the ten
 * outcomes move together. The test does not know that, counts n = tasks * k,
 * and shrinks the standard error by roughly the square root of the design
 * effect. With eight tasks run ten times each and outcomes that are constant
 * within a task, flipping two tasks from always-fail to always-pass produces
 * p = 0.001 here and p = 0.5 from the paired test that treats the task as the
 * unit. One of those numbers replicates.
 *
 * Never gate on this. Print it next to the clustered result when they
 * disagree, which is the only reason it is here.
 */
export function pooledAttemptPValue(n1: number, c1: number, n2: number, c2: number): number {
  if (n1 <= 0 || n2 <= 0) return 1;
  const p1 = c1 / n1;
  const p2 = c2 / n2;
  const pooled = (c1 + c2) / (n1 + n2);
  const se = Math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2));
  // se is zero only when every attempt in both arms shared an outcome, which
  // forces p1 === p2; there is nothing to detect.
  if (se === 0) return 1;
  const z = Math.abs(p2 - p1) / se;
  return 2 * (1 - normalCdf(z));
}
