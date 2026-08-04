import { describe, expect, it } from 'vitest';
import {
  clusterStats,
  GateError,
  normalCdf,
  passAtK,
  passHatK,
  pooledAttemptPValue,
} from '../src/index.js';

/** Enumerate every k-subset of n attempts where the first c are successes. */
function bruteForce(n: number, c: number, k: number, want: 'any' | 'all'): number {
  let subsets = 0;
  let hits = 0;
  for (let mask = 0; mask < 1 << n; mask++) {
    let drawn = 0;
    let successes = 0;
    for (let i = 0; i < n; i++) {
      if (mask & (1 << i)) {
        drawn++;
        if (i < c) successes++;
      }
    }
    if (drawn !== k) continue;
    subsets++;
    if (want === 'any' ? successes > 0 : successes === k) hits++;
  }
  return hits / subsets;
}

describe('unbiased estimators', () => {
  it('passAtK matches exhaustive enumeration of every k-subset', () => {
    for (let n = 2; n <= 8; n++) {
      for (let c = 0; c <= n; c++) {
        for (let k = 1; k <= n; k++) {
          expect(passAtK(n, c, k)).toBeCloseTo(bruteForce(n, c, k, 'any'), 10);
        }
      }
    }
  });

  it('passHatK matches exhaustive enumeration of every k-subset', () => {
    for (let n = 2; n <= 8; n++) {
      for (let c = 0; c <= n; c++) {
        for (let k = 1; k <= n; k++) {
          expect(passHatK(n, c, k)).toBeCloseTo(bruteForce(n, c, k, 'all'), 10);
        }
      }
    }
  });

  it('collapses to the observed pass rate at k = 1', () => {
    expect(passAtK(10, 3, 1)).toBeCloseTo(0.3, 12);
    expect(passHatK(10, 3, 1)).toBeCloseTo(0.3, 12);
  });

  it('is 0 for a task that never passed and 1 for one that always did', () => {
    expect(passAtK(10, 0, 5)).toBe(0);
    expect(passHatK(10, 0, 5)).toBe(0);
    expect(passAtK(10, 10, 5)).toBe(1);
    expect(passHatK(10, 10, 5)).toBe(1);
  });

  it('reports pass^k of 0 whenever fewer than k attempts succeeded', () => {
    expect(passHatK(10, 4, 5)).toBe(0);
    expect(passHatK(10, 5, 5)).toBeCloseTo(1 / 252, 12);
  });

  it('reports pass@k of 1 whenever fewer than k attempts failed', () => {
    expect(passAtK(10, 6, 5)).toBe(1);
    expect(passAtK(10, 5, 5)).toBeCloseTo(1 - 1 / 252, 12);
  });

  it('differs from the biased plug-in, in the direction that matters', () => {
    // 1 - (1 - c/n)^k is what most eval scripts compute. At one success in ten
    // it understates pass@5 by nine points, and it understates it most for the
    // marginal tasks a regression gate is deciding about.
    const plugIn = 1 - (1 - 1 / 10) ** 5;
    expect(plugIn).toBeCloseTo(0.40951, 5);
    expect(passAtK(10, 1, 5)).toBeCloseTo(0.5, 10);
  });

  it('is monotone in the success count', () => {
    let previousAt = -1;
    let previousHat = -1;
    for (let c = 0; c <= 20; c++) {
      const at = passAtK(20, c, 5);
      const hat = passHatK(20, c, 5);
      expect(at).toBeGreaterThanOrEqual(previousAt);
      expect(hat).toBeGreaterThanOrEqual(previousHat);
      previousAt = at;
      previousHat = hat;
    }
  });

  it('stays finite at counts where a factorial form would overflow', () => {
    const at = passAtK(2000, 1000, 20);
    const hat = passHatK(2000, 1000, 20);
    expect(Number.isFinite(at)).toBe(true);
    expect(Number.isFinite(hat)).toBe(true);
    expect(hat).toBeGreaterThan(0);
    expect(hat).toBeLessThan(1);
  });

  it('refuses to estimate at k above the number of attempts run', () => {
    expect(() => passAtK(3, 2, 5)).toThrow(GateError);
    expect(() => passHatK(3, 2, 5)).toThrow(/at least k attempts/);
  });

  it('refuses fractional counts, which usually mean a rate was passed as a count', () => {
    expect(() => passAtK(10, 0.5, 2)).toThrow(/integer counts/);
  });

  it('refuses more successes than attempts', () => {
    expect(() => passHatK(5, 6, 2)).toThrow(GateError);
  });
});

describe('clustering diagnostics', () => {
  it('reports an intra-cluster correlation of 1 when repeats are perfectly redundant', () => {
    const clusters = [
      { n: 10, c: 10 },
      { n: 10, c: 10 },
      { n: 10, c: 0 },
      { n: 10, c: 0 },
    ];
    const stats = clusterStats(clusters);
    expect(stats.intraClusterCorrelation).toBeCloseTo(1, 10);
    expect(stats.designEffect).toBeCloseTo(10, 10);
    // Forty attempts carrying the information of four.
    expect(stats.effectiveSampleSize).toBeCloseTo(4, 10);
  });

  it('reports no clustering when every task shares the same pass rate', () => {
    const clusters = Array.from({ length: 6 }, () => ({ n: 10, c: 5 }));
    const stats = clusterStats(clusters);
    expect(stats.intraClusterCorrelation).toBe(0);
    expect(stats.designEffect).toBe(1);
    expect(stats.effectiveSampleSize).toBe(60);
  });

  it('uses the size-adjusted cluster size so one over-retried task cannot inflate the design effect', () => {
    const stats = clusterStats([
      { n: 100, c: 100 },
      { n: 2, c: 0 },
      { n: 2, c: 0 },
    ]);
    // The plain mean size is 34.7; the adjusted size is far smaller, because
    // the information is not spread evenly across the clusters.
    expect(stats.meanClusterSize).toBeLessThan(34);
  });

  it('degrades gracefully with fewer than two clusters', () => {
    expect(clusterStats([]).designEffect).toBe(1);
    expect(clusterStats([{ n: 10, c: 4 }]).designEffect).toBe(1);
  });
});

describe('the attempt-pooled test, kept only as a foil', () => {
  it('calls two flipped tasks out of eight highly significant', () => {
    // 8 tasks, 10 deterministic repeats each: baseline 40/80, candidate 60/80.
    const p = pooledAttemptPValue(80, 40, 80, 60);
    expect(p).toBeLessThan(0.01);
  });

  it('gets more confident purely from re-running the same tasks', () => {
    const atTen = pooledAttemptPValue(80, 40, 80, 60);
    const atForty = pooledAttemptPValue(320, 160, 320, 240);
    expect(atForty).toBeLessThan(atTen / 100);
  });

  it('returns 1 when nothing can be detected', () => {
    expect(pooledAttemptPValue(10, 10, 10, 10)).toBe(1);
    expect(pooledAttemptPValue(0, 0, 10, 5)).toBe(1);
  });

  it('has a normal CDF good enough for a p-value', () => {
    expect(normalCdf(0)).toBeCloseTo(0.5, 6);
    expect(normalCdf(1.959964)).toBeCloseTo(0.975, 5);
    expect(normalCdf(-1.959964)).toBeCloseTo(0.025, 5);
  });
});
