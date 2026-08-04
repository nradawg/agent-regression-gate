import { describe, expect, it } from 'vitest';
import { gate, GateError, type Attempt, type GateInput, type GateOptions } from '../src/index.js';

function runs(taskId: string, attempts: number, successes: number, trajectory?: string[]): Attempt[] {
  return Array.from({ length: attempts }, (_, i) => {
    const attempt: Attempt = { taskId, passed: i < successes };
    if (trajectory) attempt.trajectory = [...trajectory];
    return attempt;
  });
}

const OPTIONS: GateOptions = {
  k: 5,
  slaMetric: 'passHatK',
  tolerance: 0.05,
  seed: 42,
  resamples: 800,
};

/**
 * Eight tasks run ten times each, with outcomes constant inside a task. Two
 * tasks go from always-failing to always-passing; the other six do not move.
 * Attempt-level: 40/80 to 60/80. Task-level: 2 of 8.
 */
function clusteredSuite(repeats = 10): GateInput {
  const baseline: Attempt[] = [];
  const candidate: Attempt[] = [];
  for (let i = 0; i < 8; i++) {
    const id = `task-${i}`;
    baseline.push(...runs(id, repeats, i < 4 ? repeats : 0));
    candidate.push(...runs(id, repeats, i < 6 ? repeats : 0));
  }
  return { baseline, candidate };
}

/**
 * Eight reliable tasks made flaky (10/10 to 8/10) and eight hopeless tasks
 * made occasionally lucky (0/10 to 2/10). pass@5 rises, pass^5 falls, by the
 * same amount.
 */
function divergentSuite(): GateInput {
  const baseline: Attempt[] = [];
  const candidate: Attempt[] = [];
  for (let i = 0; i < 8; i++) {
    baseline.push(...runs(`reliable-${i}`, 10, 10));
    candidate.push(...runs(`reliable-${i}`, 10, 8));
    baseline.push(...runs(`hopeless-${i}`, 10, 0));
    candidate.push(...runs(`hopeless-${i}`, 10, 2));
  }
  return { baseline, candidate };
}

describe('the unit of independence', () => {
  it('does not repeat the attempt-pooled test the way a naive gate would', () => {
    const report = gate(clusteredSuite(), OPTIONS);
    // What an attempt-level two-proportion test would have printed.
    expect(report.independence.naivePooledPValue).toBeLessThan(0.01);
    // What a test with the task as the unit actually finds: two of eight
    // tasks moved, which four coin flips would reproduce half the time.
    expect(report.passHatK.pValue).toBeCloseTo(0.5, 10);
  });

  it('enumerates the permutation distribution exactly for a small suite', () => {
    const report = gate(clusteredSuite(), OPTIONS);
    expect(report.passHatK.exactPermutation).toBe(true);
    expect(report.passAtK.exactPermutation).toBe(true);
  });

  it('warns, in full sentences, when the two tests disagree', () => {
    const report = gate(clusteredSuite(), OPTIONS);
    const warning = report.warnings.find((w) => w.includes('two-proportion test'));
    expect(warning).toBeDefined();
    expect(warning).toContain('Do not');
    expect(warning).toContain('independent samples');
  });

  it('measures how little the extra repeats were worth', () => {
    const report = gate(clusteredSuite(), OPTIONS);
    expect(report.independence.naiveSampleSize).toBe(160);
    expect(report.independence.intraTaskCorrelation).toBeCloseTo(1, 10);
    expect(report.independence.designEffect).toBeCloseTo(10, 10);
    // One independent observation per (task, arm), which is 16, not 160.
    expect(report.independence.effectiveSampleSize).toBeCloseTo(16, 10);
  });

  it('does not become more confident when the same tasks are re-run six times over', () => {
    const ten = gate(clusteredSuite(10), OPTIONS);
    const sixty = gate(clusteredSuite(60), OPTIONS);
    // The task-level evidence is identical, because the tasks are identical.
    expect(sixty.passHatK.pValue).toBe(ten.passHatK.pValue);
    expect(sixty.passHatK.delta).toBeCloseTo(ten.passHatK.delta, 12);
    // The attempt-level number, meanwhile, drops by orders of magnitude for
    // no reason other than the harness looping more times.
    expect(sixty.independence.naivePooledPValue).toBeLessThan(
      ten.independence.naivePooledPValue / 100,
    );
  });

  it('reports no clustering when every task has the same pass rate', () => {
    const baseline: Attempt[] = [];
    const candidate: Attempt[] = [];
    for (let i = 0; i < 6; i++) {
      baseline.push(...runs(`t${i}`, 10, 5));
      candidate.push(...runs(`t${i}`, 10, 5));
    }
    const report = gate({ baseline, candidate }, OPTIONS);
    expect(report.independence.intraTaskCorrelation).toBe(0);
    expect(report.independence.designEffect).toBe(1);
    expect(report.independence.effectiveSampleSize).toBe(120);
  });

  it('refuses a single-task suite and explains that repeats are not evidence', () => {
    const input: GateInput = {
      baseline: runs('only', 40, 20),
      candidate: runs('only', 40, 30),
    };
    expect(() => gate(input, OPTIONS)).toThrow(GateError);
    expect(() => gate(input, OPTIONS)).toThrow(/only more tasks buy evidence|more tasks/i);
  });
});

describe('pass@k is not pass^k', () => {
  it('moves them in opposite directions on the same run', () => {
    const report = gate(divergentSuite(), OPTIONS);
    expect(report.passAtK.delta).toBeCloseTo(0.38889, 4);
    expect(report.passHatK.delta).toBeCloseTo(-0.38889, 4);
    expect(report.divergence).toBe(true);
  });

  it('reaches opposite verdicts on the same data depending on the declared SLA', () => {
    const input = divergentSuite();
    const asCapability = gate(input, { ...OPTIONS, slaMetric: 'passAtK' });
    const asReliability = gate(input, { ...OPTIONS, slaMetric: 'passHatK' });
    expect(asCapability.verdict).toBe('pass');
    expect(asReliability.verdict).toBe('fail');
    // Same numbers in both reports; only the metric the verdict reads changes.
    expect(asCapability.passHatK.delta).toBeCloseTo(asReliability.passHatK.delta, 12);
  });

  it('names both numbers in the divergence warning', () => {
    const report = gate(divergentSuite(), OPTIONS);
    const warning = report.warnings.find((w) => w.includes('disagree about the direction'));
    expect(warning).toBeDefined();
    expect(warning).toContain('pass@5');
    expect(warning).toContain('pass^5');
  });

  it('carries both metrics regardless of which one the verdict used', () => {
    const report = gate(divergentSuite(), { ...OPTIONS, slaMetric: 'passAtK' });
    expect(report.passHatK.delta).toBeLessThan(-0.3);
    expect(report.passAtK.delta).toBeGreaterThan(0.3);
  });

  it('reports the per-task split that produces the divergence', () => {
    const report = gate(divergentSuite(), OPTIONS);
    const reliable = report.perTask.find((t) => t.taskId === 'reliable-0');
    const hopeless = report.perTask.find((t) => t.taskId === 'hopeless-0');
    expect(reliable?.deltaPassAtK).toBeCloseTo(0, 10);
    expect(reliable?.deltaPassHatK).toBeCloseTo(-0.77778, 4);
    expect(hopeless?.deltaPassAtK).toBeCloseTo(0.77778, 4);
    expect(hopeless?.deltaPassHatK).toBeCloseTo(0, 10);
  });

  it('does not flag divergence when the two metrics agree', () => {
    const report = gate(clusteredSuite(), OPTIONS);
    expect(report.divergence).toBe(false);
    expect(report.warnings.some((w) => w.includes('disagree about the direction'))).toBe(false);
  });

  it('collapses to one number at k = 1', () => {
    const baseline: Attempt[] = [];
    const candidate: Attempt[] = [];
    for (let i = 0; i < 6; i++) {
      baseline.push(...runs(`t${i}`, 10, 6));
      candidate.push(...runs(`t${i}`, 10, 4));
    }
    const report = gate({ baseline, candidate }, { ...OPTIONS, k: 1 });
    expect(report.passAtK.delta).toBeCloseTo(report.passHatK.delta, 12);
    expect(report.divergence).toBe(false);
  });
});

describe('the verdict is a non-inferiority decision', () => {
  it('calls a zero delta with real uncertainty inconclusive, not a pass', () => {
    const baseline: Attempt[] = [];
    const candidate: Attempt[] = [];
    for (let i = 0; i < 6; i++) {
      baseline.push(...runs(`t${i}`, 10, 5));
      candidate.push(...runs(`t${i}`, 10, 5));
    }
    const report = gate({ baseline, candidate }, { ...OPTIONS, tolerance: 0 });
    expect(report.passHatK.delta).toBeCloseTo(0, 12);
    expect(report.verdict).toBe('inconclusive');
    expect(report.passHatK.ci[0]).toBeLessThan(0);
    expect(report.reason).toContain('cannot tell');
  });

  it('passes the same zero delta once the tolerance is wide enough to be ruled out', () => {
    const baseline: Attempt[] = [];
    const candidate: Attempt[] = [];
    for (let i = 0; i < 6; i++) {
      baseline.push(...runs(`t${i}`, 10, 5));
      candidate.push(...runs(`t${i}`, 10, 5));
    }
    const report = gate({ baseline, candidate }, { ...OPTIONS, tolerance: 0.6 });
    expect(report.verdict).toBe('pass');
  });

  it('passes at zero tolerance only when there is no uncertainty left', () => {
    const baseline: Attempt[] = [];
    const candidate: Attempt[] = [];
    for (let i = 0; i < 6; i++) {
      const successes = i < 3 ? 10 : 0;
      baseline.push(...runs(`t${i}`, 10, successes));
      candidate.push(...runs(`t${i}`, 10, successes));
    }
    const report = gate({ baseline, candidate }, { ...OPTIONS, tolerance: 0 });
    expect(report.passHatK.ci).toEqual([0, 0]);
    expect(report.verdict).toBe('pass');
  });

  it('fails a regression that exceeds the declared margin', () => {
    const report = gate(divergentSuite(), { ...OPTIONS, tolerance: 0.05 });
    expect(report.verdict).toBe('fail');
    expect(report.reason).toContain('larger than the margin');
    expect(report.passHatK.ci[1]).toBeLessThan(-0.05);
  });

  it('passes a real but small regression, and says so', () => {
    // Every task drops from 10/10 to 9/10 at k = 1: a genuine two-sided
    // significant regression of ten points, inside a 25-point margin.
    const baseline: Attempt[] = [];
    const candidate: Attempt[] = [];
    for (let i = 0; i < 10; i++) {
      baseline.push(...runs(`t${i}`, 10, 10));
      candidate.push(...runs(`t${i}`, 10, 9));
    }
    const report = gate({ baseline, candidate }, { ...OPTIONS, k: 1, tolerance: 0.25 });
    expect(report.verdict).toBe('pass');
    expect(report.passHatK.ci[1]).toBeLessThan(0);
    const warning = report.warnings.find((w) => w.includes('smaller than the tolerance'));
    expect(warning).toBeDefined();
    expect(warning).toContain('spend the whole margin');
  });

  it('names the metric, the interval and the task count in the reason', () => {
    const report = gate(divergentSuite(), OPTIONS);
    expect(report.reason).toContain('pass^5');
    expect(report.reason).toContain('16 tasks');
    expect(report.reason).toMatch(/95% CI/);
  });

  it('reports tolerance and k back so a stored report is self-describing', () => {
    const report = gate(divergentSuite(), OPTIONS);
    expect(report.k).toBe(5);
    expect(report.tolerance).toBe(0.05);
    expect(report.slaMetric).toBe('passHatK');
  });
});

describe('reproducibility', () => {
  it('returns an identical report for an identical seed', () => {
    const input = divergentSuite();
    expect(gate(input, OPTIONS)).toEqual(gate(input, OPTIONS));
  });

  it('keeps the point estimates fixed when only the seed changes', () => {
    const input = divergentSuite();
    const a = gate(input, OPTIONS);
    const b = gate(input, { ...OPTIONS, seed: 7 });
    expect(b.passHatK.delta).toBe(a.passHatK.delta);
    expect(b.passHatK.baseline).toBe(a.passHatK.baseline);
    expect(b.passAtK.candidate).toBe(a.passAtK.candidate);
    expect(b.passHatK.pValue).toBe(a.passHatK.pValue); // exact enumeration ignores the seed
  });

  it('does not depend on the order the harness emitted rows in', () => {
    const input = divergentSuite();
    const shuffled: GateInput = {
      baseline: [...input.baseline].reverse(),
      candidate: [...input.candidate].reverse(),
    };
    expect(gate(shuffled, OPTIONS)).toEqual(gate(input, OPTIONS));
  });

  it('sorts per-task results by task id', () => {
    const report = gate(divergentSuite(), OPTIONS);
    const ids = report.perTask.map((t) => t.taskId);
    expect(ids).toEqual([...ids].sort());
  });
});

describe('refusals', () => {
  const base = clusteredSuite();

  it('rejects a task that ran in only one arm', () => {
    const input: GateInput = {
      baseline: [...base.baseline, ...runs('extra', 10, 5)],
      candidate: base.candidate,
    };
    expect(() => gate(input, OPTIONS)).toThrow(/ran in the baseline arm but not the candidate arm/);
  });

  it('rejects a task that appeared only in the candidate arm', () => {
    const input: GateInput = {
      baseline: base.baseline,
      candidate: [...base.candidate, ...runs('extra', 10, 5)],
    };
    expect(() => gate(input, OPTIONS)).toThrow(/ran in the candidate arm but not the baseline arm/);
  });

  it('rejects a task with fewer attempts than k, naming the estimator', () => {
    const input: GateInput = {
      baseline: [...runs('a', 3, 2), ...runs('b', 5, 3)],
      candidate: [...runs('a', 5, 2), ...runs('b', 5, 3)],
    };
    expect(() => gate(input, OPTIONS)).toThrow(/3 baseline attempts but k is 5/);
    expect(() => gate(input, OPTIONS)).toThrow(/C\(c, k\)\/C\(n, k\)/);
  });

  it('rejects a missing or invalid slaMetric', () => {
    expect(() => gate(base, { ...OPTIONS, slaMetric: 'pass' as never })).toThrow(
      /slaMetric must be "passAtK" or "passHatK"/,
    );
  });

  it('rejects a k that is not a positive integer', () => {
    expect(() => gate(base, { ...OPTIONS, k: 0 })).toThrow(/k must be a positive integer/);
    expect(() => gate(base, { ...OPTIONS, k: 2.5 })).toThrow(GateError);
  });

  it('rejects a tolerance outside [0, 1)', () => {
    expect(() => gate(base, { ...OPTIONS, tolerance: -0.1 })).toThrow(/tolerance must be a number/);
    expect(() => gate(base, { ...OPTIONS, tolerance: 1 })).toThrow(GateError);
    expect(() => gate(base, { ...OPTIONS, tolerance: Number.NaN })).toThrow(GateError);
  });

  it('rejects a non-integer seed, because a gate has to be reproducible', () => {
    expect(() => gate(base, { ...OPTIONS, seed: 1.5 })).toThrow(/seed must be an integer/);
    expect(() => gate(base, { ...OPTIONS, seed: undefined as never })).toThrow(GateError);
  });

  it('rejects an alpha that would collapse the interval', () => {
    expect(() => gate(base, { ...OPTIONS, alpha: 0.5 })).toThrow(/alpha must be in/);
    expect(() => gate(base, { ...OPTIONS, alpha: 0 })).toThrow(GateError);
  });

  it('rejects a resample count too small for a percentile interval', () => {
    expect(() => gate(base, { ...OPTIONS, resamples: 50 })).toThrow(/at least 200/);
  });

  it('rejects a trajectory threshold above the maximum possible distance', () => {
    expect(() => gate(base, { ...OPTIONS, trajectoryChangeThreshold: 1.5 })).toThrow(
      /normalized edit distance/,
    );
  });

  it('rejects an empty arm', () => {
    expect(() => gate({ baseline: [], candidate: base.candidate }, OPTIONS)).toThrow(
      /baseline arm is empty/,
    );
  });

  it('rejects a non-boolean passed rather than applying truthiness', () => {
    const bad: Attempt[] = [...base.baseline];
    bad[0] = { taskId: 'task-0', passed: 'false' as never };
    expect(() => gate({ baseline: bad, candidate: base.candidate }, OPTIONS)).toThrow(
      /not a boolean/,
    );
  });

  it('rejects an empty task id, which would silently merge unrelated runs', () => {
    const bad: Attempt[] = [...base.baseline, { taskId: '', passed: true }];
    expect(() => gate({ baseline: bad, candidate: base.candidate }, OPTIONS)).toThrow(/taskId/);
  });

  it('rejects a non-object attempt', () => {
    const bad = [...base.baseline, null] as unknown as Attempt[];
    expect(() => gate({ baseline: bad, candidate: base.candidate }, OPTIONS)).toThrow(
      /not an attempt record/,
    );
  });

  it('reports every refusal as a GateError with a code', () => {
    try {
      gate({ baseline: base.baseline, candidate: [...base.candidate, ...runs('x', 10, 1)] }, OPTIONS);
      throw new Error('expected a refusal');
    } catch (error) {
      expect(error).toBeInstanceOf(GateError);
      expect((error as GateError).code).toBe('unpaired');
      expect((error as GateError).name).toBe('GateError');
    }
  });
});

describe('unbalanced arms', () => {
  it('still compares tasks run a different number of times, and warns about it', () => {
    const baseline: Attempt[] = [];
    const candidate: Attempt[] = [];
    for (let i = 0; i < 6; i++) {
      baseline.push(...runs(`t${i}`, 20, i < 3 ? 20 : 0));
      candidate.push(...runs(`t${i}`, 5, i < 3 ? 5 : 0));
    }
    const report = gate({ baseline, candidate }, OPTIONS);
    expect(report.passHatK.delta).toBeCloseTo(0, 10);
    const warning = report.warnings.find((w) => w.includes('different number of times'));
    expect(warning).toBeDefined();
    expect(warning).toContain('not missing');
  });
});
