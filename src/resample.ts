import type { Estimator } from './estimators.js';

/**
 * Resampling with the task as the unit.
 *
 * Every procedure in this file resamples tasks, never attempts. That single
 * choice is what separates a delta that replicates from one that does not:
 * resampling attempts asks "what if this task had gone differently?", which is
 * a question about the noise you already measured, while resampling tasks asks
 * "what if we had drawn a different benchmark?", which is the question a gate
 * is actually for.
 */

/** mulberry32. Small, fast, and reproducible across engines, which is the whole requirement. */
export function makeRng(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Derive an independent stream from the caller's seed.
 *
 * Each procedure gets its own stream so that adding a metric to the report
 * does not shift the confidence interval of the metrics already in it. Sharing
 * one stream makes every number depend on the order the report happens to be
 * assembled in, and then a refactor looks like a statistical change.
 */
export function deriveSeed(seed: number, tag: number): number {
  return Math.imul(seed ^ tag, 0x9e3779b1) | 0;
}

export interface ArmCounts {
  attempts: number;
  successes: number;
}

export interface PairedCounts {
  baseline: ArmCounts;
  candidate: ArmCounts;
}

function percentile(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return 0;
  const position = (sorted.length - 1) * q;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  const a = sorted[lower] as number;
  const b = sorted[upper] as number;
  return a + (b - a) * (position - lower);
}

/** Draw a fresh success count by resampling the task's own outcome vector with replacement. */
function resampleSuccesses(arm: ArmCounts, rng: () => number): number {
  const p = arm.successes / arm.attempts;
  let successes = 0;
  for (let i = 0; i < arm.attempts; i++) if (rng() < p) successes++;
  return successes;
}

/**
 * Percentile interval for the mean paired delta, from a two-stage cluster
 * bootstrap: draw tasks with replacement, then redraw each task's attempts
 * inside each arm.
 *
 * The second stage matters. Holding the per-task estimates fixed prices only
 * the variation between tasks and reports an interval that is too narrow for
 * any suite run at five or ten repeats, because a per-task pass^5 built from
 * ten attempts carries real Monte Carlo error of its own. The first stage
 * alone is the common shortcut and it is the optimistic one.
 */
export function clusterBootstrapCi(
  tasks: readonly PairedCounts[],
  k: number,
  estimator: Estimator,
  resamples: number,
  alpha: number,
  rng: () => number,
): [number, number] {
  const taskCount = tasks.length;
  const deltas: number[] = new Array<number>(resamples);
  for (let b = 0; b < resamples; b++) {
    let sum = 0;
    for (let i = 0; i < taskCount; i++) {
      const task = tasks[Math.floor(rng() * taskCount)] as PairedCounts;
      const baseline = estimator(
        task.baseline.attempts,
        resampleSuccesses(task.baseline, rng),
        k,
      );
      const candidate = estimator(
        task.candidate.attempts,
        resampleSuccesses(task.candidate, rng),
        k,
      );
      sum += candidate - baseline;
    }
    deltas[b] = sum / taskCount;
  }
  deltas.sort((x, y) => x - y);
  return [percentile(deltas, alpha / 2), percentile(deltas, 1 - alpha / 2)];
}

export interface PermutationResult {
  pValue: number;
  exact: boolean;
}

/**
 * Two-sided paired randomization test on the per-task deltas.
 *
 * Under the null that the change did nothing, the two arm labels on a given
 * task are exchangeable, and swapping them negates that task's delta exactly.
 * So the reference distribution is the 2^T sign assignments of the observed
 * deltas — nothing else in the data is free to move, and in particular the
 * individual attempts are not, which is precisely the licence an attempt-level
 * test takes.
 *
 * Enumerated exactly for small suites. Sampled otherwise, with the observed
 * assignment counted in both numerator and denominator so the p-value can
 * never be reported as zero.
 */
export function signFlipPValue(
  deltas: readonly number[],
  resamples: number,
  rng: () => number,
): PermutationResult {
  const t = deltas.length;
  const observed = Math.abs(deltas.reduce((s, d) => s + d, 0) / t);
  // Ties are the common case here: most tasks move by exactly zero, so many
  // sign assignments reproduce the observed mean bit for bit. Comparing with a
  // strict > would drop them and understate the p-value.
  const epsilon = 1e-12;

  const EXHAUSTIVE_LIMIT = 16;
  if (t <= EXHAUSTIVE_LIMIT) {
    const total = 2 ** t;
    let atLeastAsExtreme = 0;
    for (let mask = 0; mask < total; mask++) {
      let sum = 0;
      for (let i = 0; i < t; i++) {
        const d = deltas[i] as number;
        sum += (mask >> i) & 1 ? -d : d;
      }
      if (Math.abs(sum / t) >= observed - epsilon) atLeastAsExtreme++;
    }
    return { pValue: atLeastAsExtreme / total, exact: true };
  }

  let atLeastAsExtreme = 0;
  for (let b = 0; b < resamples; b++) {
    let sum = 0;
    for (let i = 0; i < t; i++) {
      const d = deltas[i] as number;
      sum += rng() < 0.5 ? -d : d;
    }
    if (Math.abs(sum / t) >= observed - epsilon) atLeastAsExtreme++;
  }
  return { pValue: (atLeastAsExtreme + 1) / (resamples + 1), exact: false };
}
