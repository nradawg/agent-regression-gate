import { describe, expect, it } from 'vitest';
import {
  editDistance,
  gate,
  GateError,
  modalTrajectory,
  normalizedDistance,
  type Attempt,
  type GateInput,
  type GateOptions,
} from '../src/index.js';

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
  tolerance: 0.2,
  seed: 11,
  resamples: 400,
};

const SHORT = ['search', 'read', 'answer'];
const LONG = ['search', 'read', 'write', 'verify', 'answer'];

describe('sequence primitives', () => {
  it('scores identical sequences as zero', () => {
    expect(editDistance(SHORT, [...SHORT])).toBe(0);
    expect(normalizedDistance(SHORT, [...SHORT])).toBe(0);
  });

  it('counts insertions', () => {
    expect(editDistance(SHORT, LONG)).toBe(2);
    expect(normalizedDistance(SHORT, LONG)).toBeCloseTo(0.4, 10);
  });

  it('counts substitutions and reorderings', () => {
    expect(editDistance(['a', 'b'], ['b', 'a'])).toBe(2);
    expect(editDistance(['a', 'b', 'c'], ['a', 'c'])).toBe(1);
  });

  it('handles empty sequences on either side', () => {
    expect(editDistance([], ['a', 'b'])).toBe(2);
    expect(editDistance(['a', 'b'], [])).toBe(2);
    expect(normalizedDistance([], [])).toBe(0);
  });

  it('is symmetric', () => {
    expect(editDistance(LONG, SHORT)).toBe(editDistance(SHORT, LONG));
  });

  it('normalizes by the longer sequence, so the same edit matters less in a longer run', () => {
    const shortRun = normalizedDistance(['a', 'b'], ['a', 'b', 'c']);
    const longRun = normalizedDistance(
      Array.from({ length: 20 }, (_, i) => `s${i}`),
      [...Array.from({ length: 20 }, (_, i) => `s${i}`), 'c'],
    );
    expect(shortRun).toBeGreaterThan(longRun);
  });

  it('picks the most frequent trajectory', () => {
    expect(modalTrajectory([['a'], ['a'], ['b']])).toEqual(['a']);
  });

  it('breaks ties on content, not on the order the harness logged them', () => {
    expect(modalTrajectory([['b'], ['a']])).toEqual(['a']);
    expect(modalTrajectory([['a'], ['b']])).toEqual(['a']);
  });

  it('returns an empty sequence for no trajectories', () => {
    expect(modalTrajectory([])).toEqual([]);
  });
});

describe('trajectory deltas inside the gate', () => {
  function silentSuite(): GateInput {
    const baseline: Attempt[] = [];
    const candidate: Attempt[] = [];
    for (let i = 0; i < 4; i++) {
      baseline.push(...runs(`t${i}`, 10, 8, SHORT));
      candidate.push(...runs(`t${i}`, 10, 8, LONG));
    }
    return { baseline, candidate };
  }

  it('finds tasks whose outcome held still while the path changed', () => {
    const report = gate(silentSuite(), OPTIONS);
    expect(report.passHatK.delta).toBe(0);
    expect(report.trajectory?.tasksCompared).toBe(4);
    expect(report.trajectory?.changed).toHaveLength(4);
    expect(report.trajectory?.silentChanges).toHaveLength(4);
  });

  it('warns that an outcome-only diff would have called it no change', () => {
    const report = gate(silentSuite(), OPTIONS);
    const warning = report.warnings.find((w) => w.includes('unchanged pass rate'));
    expect(warning).toBeDefined();
    expect(warning).toContain('no change');
  });

  it('reports the tools that appeared and disappeared', () => {
    const report = gate(silentSuite(), OPTIONS);
    expect(report.trajectory?.newTools).toEqual(['verify', 'write']);
    expect(report.trajectory?.droppedTools).toEqual([]);
    expect(report.trajectory?.meanStepDelta).toBeCloseTo(2, 10);
  });

  it('reports the per-task distance', () => {
    const report = gate(silentSuite(), OPTIONS);
    const first = report.trajectory?.changed[0];
    expect(first?.taskId).toBe('t0');
    expect(first?.modalDistance).toBeCloseTo(0.4, 10);
    expect(first?.baselineSteps).toBe(3);
    expect(first?.candidateSteps).toBe(5);
    expect(first?.outcomeUnchanged).toBe(true);
  });

  it('does not call a change silent when the pass rate moved too', () => {
    const baseline: Attempt[] = [];
    const candidate: Attempt[] = [];
    for (let i = 0; i < 4; i++) {
      baseline.push(...runs(`t${i}`, 10, 8, SHORT));
      candidate.push(...runs(`t${i}`, 10, 5, LONG));
    }
    const report = gate({ baseline, candidate }, OPTIONS);
    expect(report.trajectory?.changed).toHaveLength(4);
    expect(report.trajectory?.silentChanges).toHaveLength(0);
  });

  it('reports nothing changed when the trajectories match', () => {
    const baseline: Attempt[] = [];
    const candidate: Attempt[] = [];
    for (let i = 0; i < 4; i++) {
      baseline.push(...runs(`t${i}`, 10, 8, SHORT));
      candidate.push(...runs(`t${i}`, 10, 8, SHORT));
    }
    const report = gate({ baseline, candidate }, OPTIONS);
    expect(report.trajectory?.changed).toEqual([]);
    expect(report.trajectory?.meanStepDelta).toBe(0);
  });

  it('treats a recorded empty trajectory as a real observation, not a gap', () => {
    const baseline: Attempt[] = [];
    const candidate: Attempt[] = [];
    for (let i = 0; i < 4; i++) {
      baseline.push(...runs(`t${i}`, 10, 8, []));
      candidate.push(...runs(`t${i}`, 10, 8, []));
    }
    const report = gate({ baseline, candidate }, OPTIONS);
    expect(report.trajectory?.tasksCompared).toBe(4);
    expect(report.trajectory?.tasksSkipped).toBe(0);
    expect(report.trajectory?.changed).toEqual([]);
  });

  it('skips tasks with no trajectories rather than inventing them', () => {
    const input: GateInput = {
      baseline: [...runs('a', 10, 8, SHORT), ...runs('b', 10, 8)],
      candidate: [...runs('a', 10, 8, LONG), ...runs('b', 10, 8)],
    };
    const report = gate(input, OPTIONS);
    expect(report.trajectory?.tasksCompared).toBe(1);
    expect(report.trajectory?.tasksSkipped).toBe(1);
  });

  it('skips a task recorded in one arm only', () => {
    const input: GateInput = {
      baseline: [...runs('a', 10, 8, SHORT), ...runs('b', 10, 8, SHORT)],
      candidate: [...runs('a', 10, 8, LONG), ...runs('b', 10, 8)],
    };
    const report = gate(input, OPTIONS);
    expect(report.trajectory?.tasksCompared).toBe(1);
    expect(report.trajectory?.tasksSkipped).toBe(1);
  });

  it('reports no trajectory section when nothing recorded one', () => {
    const input: GateInput = {
      baseline: [...runs('a', 10, 8), ...runs('b', 10, 8)],
      candidate: [...runs('a', 10, 8), ...runs('b', 10, 8)],
    };
    expect(gate(input, OPTIONS).trajectory).toBeNull();
  });

  it('refuses a task whose attempts are only half instrumented', () => {
    const half = [...runs('a', 5, 4, SHORT), ...runs('a', 5, 4)];
    const input: GateInput = {
      baseline: [...half, ...runs('b', 10, 8, SHORT)],
      candidate: [...runs('a', 10, 8, SHORT), ...runs('b', 10, 8, SHORT)],
    };
    expect(() => gate(input, OPTIONS)).toThrow(/trajectories on 5 of its 10 baseline attempts/);
    expect(() => gate(input, OPTIONS)).toThrow(/different facts/);
  });

  it('refuses a trajectory longer than the configured bound', () => {
    const long = Array.from({ length: 50 }, (_, i) => `step${i}`);
    const input: GateInput = {
      baseline: [...runs('a', 10, 8, long), ...runs('b', 10, 8, SHORT)],
      candidate: [...runs('a', 10, 8, SHORT), ...runs('b', 10, 8, SHORT)],
    };
    try {
      gate(input, { ...OPTIONS, maxTrajectorySteps: 20 });
      throw new Error('expected a refusal');
    } catch (error) {
      expect(error).toBeInstanceOf(GateError);
      expect((error as GateError).code).toBe('trajectoryTooLong');
      expect((error as GateError).message).toContain('maxTrajectorySteps');
    }
  });

  it('leaves the verdict alone: trajectories are a diagnostic', () => {
    const withTrajectories = gate(silentSuite(), OPTIONS);
    const bare: GateInput = {
      baseline: silentSuite().baseline.map(({ taskId, passed }) => ({ taskId, passed })),
      candidate: silentSuite().candidate.map(({ taskId, passed }) => ({ taskId, passed })),
    };
    const withoutTrajectories = gate(bare, OPTIONS);
    expect(withTrajectories.verdict).toBe(withoutTrajectories.verdict);
    expect(withTrajectories.passHatK.ci).toEqual(withoutTrajectories.passHatK.ci);
  });
});
