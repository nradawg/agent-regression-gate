/**
 * agent-regression-gate — decide whether an agent change really regressed.
 *
 * Two mistakes turn a routine eval diff into a confident wrong answer, and
 * they compound.
 *
 * THE UNIT OF INDEPENDENCE. You run 80 tasks five times each and hand 400 rows
 * to a two-proportion test. The test believes it has 400 independent samples.
 * It has 80. A task's difficulty is common to all five of its attempts, so the
 * five outcomes move together; at the extreme — the task is either doable or
 * it is not — the four repeats after the first carry no information at all.
 * Pooling them shrinks the standard error by roughly the square root of the
 * design effect, and a change that flipped two tasks comes back at p = 0.001.
 * It will not replicate, because there was never anything there to replicate.
 * Everything in this module resamples tasks, never attempts.
 *
 * PASS@K IS NOT THE SLA. pass@k is P(at least one of k attempts succeeds): a
 * capability number, right when someone gets to take the best of k. pass^k is
 * P(all k succeed): a reliability number, right when every run reaches a user.
 * They are different functions of the same data and they can move in opposite
 * directions. A change that lifts a hopeless task from 0/10 to 2/10 and drops
 * a reliable one from 10/10 to 8/10 raises pass@5 by 0.39 and lowers pass^5 by
 * 0.39 on the same two tasks. Reported on pass@k it is a large win. Shipped
 * against a per-request SLA it is a large regression. So `slaMetric` has no
 * default: the report always carries both, and the caller declares which one
 * the verdict is about.
 *
 * The gate is a non-inferiority test, not a significance test. "We did not
 * reach p < 0.05 on 40 tasks" is not evidence that nothing broke, and this
 * module will not launder it into one: when the interval cannot separate an
 * acceptable change from an unacceptable one, the verdict is `inconclusive`.
 */

import {
  clusterStats,
  passAtK,
  passHatK,
  pooledAttemptPValue,
  type Cluster,
  type Estimator,
} from './estimators.js';
import {
  clusterBootstrapCi,
  deriveSeed,
  makeRng,
  signFlipPValue,
  type PairedCounts,
} from './resample.js';
import {
  assertTrajectoryLength,
  compareTrajectories,
  type TaskTrajectories,
} from './trajectory.js';
import {
  GateError,
  type Attempt,
  type GateInput,
  type GateOptions,
  type GateReport,
  type MetricSummary,
  type SlaMetric,
  type TaskComparison,
  type Verdict,
} from './types.js';

export * from './types.js';
export { passAtK, passHatK, pooledAttemptPValue, clusterStats, normalCdf } from './estimators.js';
export { editDistance, normalizedDistance, modalTrajectory } from './trajectory.js';
export { makeRng } from './resample.js';
export { trajectoryFromMessages, attemptFromRecord, parseAttempts } from './adapters.js';
export { formatMarkdown } from './format.js';

interface ResolvedOptions {
  k: number;
  slaMetric: SlaMetric;
  tolerance: number;
  seed: number;
  alpha: number;
  resamples: number;
  trajectoryChangeThreshold: number;
  maxTrajectorySteps: number;
}

interface PairedTask extends PairedCounts {
  taskId: string;
  baselineTrajectories: string[][] | null;
  candidateTrajectories: string[][] | null;
}

const fmt = (x: number): string => x.toFixed(4);

function resolveOptions(options: GateOptions): ResolvedOptions {
  if (!Number.isInteger(options.k) || options.k < 1) {
    throw new GateError(
      `k must be a positive integer, but got ${String(options.k)}. k is the number of attempts your ` +
        `SLA is written over — "every one of k runs must work" or "one of k must work" — and both ` +
        `estimators draw exactly k of the attempts you ran. Pass the number of attempts a user gets.`,
      'badConfig',
    );
  }
  if (options.slaMetric !== 'passAtK' && options.slaMetric !== 'passHatK') {
    throw new GateError(
      `slaMetric must be "passAtK" or "passHatK", but got ${JSON.stringify(options.slaMetric)}. ` +
        `There is no default because the two can move in opposite directions on the same run: a change ` +
        `that makes hopeless tasks occasionally work and reliable tasks occasionally fail raises pass@k ` +
        `and lowers pass^k. Choose "passHatK" if every run is user-visible, "passAtK" if a human or a ` +
        `retry loop takes the best of k.`,
      'badConfig',
    );
  }
  if (!Number.isFinite(options.tolerance) || options.tolerance < 0 || options.tolerance >= 1) {
    throw new GateError(
      `tolerance must be a number in [0, 1), but got ${String(options.tolerance)}. It is the size of ` +
        `drop in the SLA metric you are willing to ship, as an absolute probability, and it is required ` +
        `because without it the gate can only report "not significant" — which on any realistic number ` +
        `of tasks is what it will always report. Pass 0 to demand no measurable regression at all.`,
      'badConfig',
    );
  }
  if (!Number.isInteger(options.seed)) {
    throw new GateError(
      `seed must be an integer, but got ${String(options.seed)}. The bootstrap and the permutation test ` +
        `both draw random numbers, and a gate that returns a different verdict when CI re-runs it is not ` +
        `a gate. Pass a fixed integer and record it next to the result.`,
      'badConfig',
    );
  }
  const alpha = options.alpha ?? 0.05;
  if (!Number.isFinite(alpha) || alpha <= 0 || alpha >= 0.5) {
    throw new GateError(
      `alpha must be in (0, 0.5), but got ${String(alpha)}. It sets the width of the confidence interval ` +
        `the verdict is read from; at or above 0.5 the interval collapses to a point estimate and the ` +
        `verdict stops accounting for sampling error at all. The usual value is 0.05.`,
      'badConfig',
    );
  }
  const resamples = options.resamples ?? 2000;
  if (!Number.isInteger(resamples) || resamples < 200) {
    throw new GateError(
      `resamples must be an integer of at least 200, but got ${String(resamples)}. The interval is read ` +
        `off the tails of the bootstrap distribution, and with fewer draws than that the ${fmt(alpha / 2)} ` +
        `percentile is determined by a handful of resamples and moves substantially with the seed.`,
      'badConfig',
    );
  }
  const threshold = options.trajectoryChangeThreshold ?? 0.2;
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
    throw new GateError(
      `trajectoryChangeThreshold must be in [0, 1], but got ${String(threshold)}. It is compared against ` +
        `a normalized edit distance, which cannot exceed 1, so a larger value silently disables the ` +
        `trajectory diagnostic instead of tightening it.`,
      'badConfig',
    );
  }
  const maxSteps = options.maxTrajectorySteps ?? 2000;
  if (!Number.isInteger(maxSteps) || maxSteps < 1) {
    throw new GateError(
      `maxTrajectorySteps must be a positive integer, but got ${String(maxSteps)}. It bounds the cost of ` +
        `the quadratic trajectory comparison. Raise it if your agents really do run that long.`,
      'badConfig',
    );
  }
  return {
    k: options.k,
    slaMetric: options.slaMetric,
    tolerance: options.tolerance,
    seed: options.seed,
    alpha,
    resamples,
    trajectoryChangeThreshold: threshold,
    maxTrajectorySteps: maxSteps,
  };
}

/** Describes a value in an error message without stringifying something huge. */
function describe(value: unknown): string {
  if (value === null) return 'null';
  if (Array.isArray(value)) return 'an array';
  return typeof value;
}

function groupByTask(arm: readonly Attempt[], armName: string): Map<string, Attempt[]> {
  if (!Array.isArray(arm)) {
    throw new GateError(
      `The ${armName} arm must be an array of attempts, but got ${describe(arm)}. Each element is one ` +
        `execution of one task: { taskId, passed }.`,
      'malformed',
    );
  }
  if (arm.length === 0) {
    throw new GateError(
      `The ${armName} arm is empty. A paired comparison needs both arms to have run the same tasks, ` +
        `and there is nothing here to pair against. Run the suite under ${armName} and pass the results.`,
      'malformed',
    );
  }
  const groups = new Map<string, Attempt[]>();
  for (let i = 0; i < arm.length; i++) {
    const attempt = arm[i];
    if (attempt === null || typeof attempt !== 'object') {
      throw new GateError(
        `${armName}[${i}] is ${attempt === null ? 'null' : typeof attempt}, not an attempt record. ` +
          `Every element must be an object with a taskId and a boolean passed.`,
        'malformed',
      );
    }
    if (typeof attempt.taskId !== 'string' || attempt.taskId.length === 0) {
      throw new GateError(
        `${armName}[${i}] has taskId ${JSON.stringify(attempt.taskId)}. Attempts are grouped and paired ` +
          `by taskId, so a missing or empty one would silently merge unrelated runs into a single task ` +
          `and pair it against the wrong baseline. Give every task a stable non-empty id.`,
        'malformed',
      );
    }
    if (typeof attempt.passed !== 'boolean') {
      throw new GateError(
        `${armName}[${i}] (task "${attempt.taskId}") has passed=${JSON.stringify(attempt.passed)}, ` +
          `which is not a boolean. A truthiness check would score the string "false" and the number 0 ` +
          `differently from each other and from what you meant, so this module will not do one. Convert ` +
          `partial credit into a pass/fail decision before calling.`,
        'malformed',
      );
    }
    if (attempt.trajectory !== undefined) {
      if (!Array.isArray(attempt.trajectory) || attempt.trajectory.some((s: unknown) => typeof s !== 'string')) {
        throw new GateError(
          `${armName}[${i}] (task "${attempt.taskId}") has a trajectory that is not an array of strings. ` +
            `A trajectory is the ordered list of step labels the agent produced, for example ` +
            `["search", "read_file", "write_file"].`,
          'malformed',
        );
      }
    }
    const existing = groups.get(attempt.taskId);
    if (existing) existing.push(attempt);
    else groups.set(attempt.taskId, [attempt]);
  }
  return groups;
}

/**
 * Collect a task's trajectories, or `null` if the harness recorded none.
 *
 * A task where some attempts carry a trajectory and others do not is rejected.
 * The two available guesses are both wrong: treat the missing ones as empty
 * and the mean step count drops for a reason that has nothing to do with the
 * agent, or drop those attempts and the trajectory summary describes a
 * different subset than the pass rate next to it.
 */
function collectTrajectories(
  taskId: string,
  arm: 'baseline' | 'candidate',
  attempts: readonly Attempt[],
  maxSteps: number,
): string[][] | null {
  const withTrajectory = attempts.filter((a) => a.trajectory !== undefined);
  if (withTrajectory.length === 0) return null;
  if (withTrajectory.length !== attempts.length) {
    throw new GateError(
      `Task "${taskId}" has trajectories on ${withTrajectory.length} of its ${attempts.length} ${arm} ` +
        `attempts. A missing trajectory and an empty trajectory are different facts, and this module ` +
        `will not guess which one you meant: filling the gaps with [] would move the mean step count on ` +
        `its own, and dropping those attempts would make the trajectory summary describe a different ` +
        `subset than the pass rate beside it. Record a trajectory for every attempt of this task, or for ` +
        `none of them.`,
      'inconsistentTrajectories',
    );
  }
  const trajectories = withTrajectory.map((a) => a.trajectory as string[]);
  for (const steps of trajectories) assertTrajectoryLength(taskId, arm, steps, maxSteps);
  return trajectories;
}

function pairArms(input: GateInput, options: ResolvedOptions): PairedTask[] {
  const baseline = groupByTask(input.baseline, 'baseline');
  const candidate = groupByTask(input.candidate, 'candidate');

  for (const [taskId, present, missingArm] of [
    ...[...baseline.keys()].map((id) => [id, 'baseline', 'candidate'] as const),
    ...[...candidate.keys()].map((id) => [id, 'candidate', 'baseline'] as const),
  ]) {
    const other = missingArm === 'candidate' ? candidate : baseline;
    if (!other.has(taskId)) {
      throw new GateError(
        `Task "${taskId}" ran in the ${present} arm but not the ${missingArm} arm. Every comparison here ` +
          `is paired at the task level, which is what makes the delta an estimate of the change rather ` +
          `than of the difference between two task sets. Dropping the task would quietly redefine what ` +
          `the delta measures, and keeping it would compare suites that are not the same suite. Run it ` +
          `in the ${missingArm} arm, or remove it from the ${present} arm.`,
        'unpaired',
      );
    }
  }

  // Sorted so that the report, the bootstrap draws and the permutation
  // enumeration do not depend on the order the harness happened to emit rows in.
  const taskIds = [...baseline.keys()].sort();

  if (taskIds.length < 2) {
    throw new GateError(
      `A paired comparison needs at least 2 tasks, but the suite has ${taskIds.length}. The task is the ` +
        `unit of inference here, so with one task the permutation test has exactly two outcomes and ` +
        `cannot produce a p-value below 0.5 no matter how many times you repeat the task. Repeats buy ` +
        `precision within a task; only more tasks buy evidence about the change.`,
      'insufficientTasks',
    );
  }

  const tasks: PairedTask[] = [];
  for (const taskId of taskIds) {
    const baselineAttempts = baseline.get(taskId) as Attempt[];
    const candidateAttempts = candidate.get(taskId) as Attempt[];
    for (const [arm, attempts] of [
      ['baseline', baselineAttempts],
      ['candidate', candidateAttempts],
    ] as const) {
      if (attempts.length < options.k) {
        throw new GateError(
          `Task "${taskId}" has ${attempts.length} ${arm} attempts but k is ${options.k}. Both estimators ` +
            `draw k of the attempts you actually ran — pass@${options.k} is 1 - C(n-c, k)/C(n, k) and ` +
            `pass^${options.k} is C(c, k)/C(n, k) — and neither is defined when n < k. Extrapolating from ` +
            `${attempts.length} runs to a ${options.k}-run guarantee is the exact overclaim this module ` +
            `exists to prevent. Run at least ${options.k} attempts of every task in both arms, or lower k.`,
          'insufficientAttempts',
        );
      }
    }
    tasks.push({
      taskId,
      baseline: {
        attempts: baselineAttempts.length,
        successes: baselineAttempts.filter((a) => a.passed).length,
      },
      candidate: {
        attempts: candidateAttempts.length,
        successes: candidateAttempts.filter((a) => a.passed).length,
      },
      baselineTrajectories: collectTrajectories(taskId, 'baseline', baselineAttempts, options.maxTrajectorySteps),
      candidateTrajectories: collectTrajectories(taskId, 'candidate', candidateAttempts, options.maxTrajectorySteps),
    });
  }
  return tasks;
}

function summarize(
  tasks: readonly PairedTask[],
  estimator: Estimator,
  options: ResolvedOptions,
  streamTag: number,
): MetricSummary {
  const { k, alpha, resamples, seed } = options;
  const baselineValues = tasks.map((t) => estimator(t.baseline.attempts, t.baseline.successes, k));
  const candidateValues = tasks.map((t) => estimator(t.candidate.attempts, t.candidate.successes, k));
  const deltas = tasks.map((_, i) => (candidateValues[i] as number) - (baselineValues[i] as number));

  // Unweighted means. Weighting by attempts would let a task that happened to
  // be retried fifty times outvote one that was run five, and the retry count
  // is a property of the harness, not of the product.
  const mean = (xs: readonly number[]): number => xs.reduce((s, x) => s + x, 0) / xs.length;

  const ci = clusterBootstrapCi(
    tasks,
    k,
    estimator,
    resamples,
    alpha,
    makeRng(deriveSeed(seed, streamTag)),
  );
  const permutation = signFlipPValue(
    deltas,
    resamples,
    makeRng(deriveSeed(seed, streamTag ^ 0x5bf03635)),
  );

  return {
    baseline: mean(baselineValues),
    candidate: mean(candidateValues),
    delta: mean(deltas),
    ci,
    pValue: permutation.pValue,
    exactPermutation: permutation.exact,
  };
}

const METRIC_LABEL: Record<SlaMetric, (k: number) => string> = {
  passAtK: (k) => `pass@${k}`,
  passHatK: (k) => `pass^${k}`,
};

/**
 * Compare two arms of an eval run and decide whether the candidate regressed.
 *
 * Throws {@link GateError} rather than guessing whenever the inputs leave the
 * comparison undefined: a task in one arm only, fewer attempts than k, a task
 * whose trajectories are half-recorded.
 */
export function gate(input: GateInput, options: GateOptions): GateReport {
  const resolved = resolveOptions(options);
  const tasks = pairArms(input, resolved);
  const { k, slaMetric, tolerance, alpha } = resolved;

  const atK = summarize(tasks, passAtK, resolved, 0x1f3b_7c11);
  const hatK = summarize(tasks, passHatK, resolved, 0x2c9e_4d07);

  const perTask: TaskComparison[] = tasks.map((t) => {
    const baseline = {
      attempts: t.baseline.attempts,
      successes: t.baseline.successes,
      passAtK: passAtK(t.baseline.attempts, t.baseline.successes, k),
      passHatK: passHatK(t.baseline.attempts, t.baseline.successes, k),
    };
    const candidate = {
      attempts: t.candidate.attempts,
      successes: t.candidate.successes,
      passAtK: passAtK(t.candidate.attempts, t.candidate.successes, k),
      passHatK: passHatK(t.candidate.attempts, t.candidate.successes, k),
    };
    return {
      taskId: t.taskId,
      baseline,
      candidate,
      deltaPassAtK: candidate.passAtK - baseline.passAtK,
      deltaPassHatK: candidate.passHatK - baseline.passHatK,
    };
  });

  // Clusters are (task, arm) pairs: the correlation that matters is between
  // repeats of one task inside one arm, which is exactly what an attempt-level
  // test assumes away.
  const clusters: Cluster[] = [];
  for (const t of tasks) {
    clusters.push({ n: t.baseline.attempts, c: t.baseline.successes });
    clusters.push({ n: t.candidate.attempts, c: t.candidate.successes });
  }
  const stats = clusterStats(clusters);
  const baselineAttempts = tasks.reduce((s, t) => s + t.baseline.attempts, 0);
  const baselineSuccesses = tasks.reduce((s, t) => s + t.baseline.successes, 0);
  const candidateAttempts = tasks.reduce((s, t) => s + t.candidate.attempts, 0);
  const candidateSuccesses = tasks.reduce((s, t) => s + t.candidate.successes, 0);
  const totalAttempts = baselineAttempts + candidateAttempts;
  const naivePooledPValue = pooledAttemptPValue(
    baselineAttempts,
    baselineSuccesses,
    candidateAttempts,
    candidateSuccesses,
  );

  const trajectoryInputs: TaskTrajectories[] = tasks.map((t) => ({
    taskId: t.taskId,
    baseline: t.baselineTrajectories,
    candidate: t.candidateTrajectories,
    baselinePassRate: t.baseline.successes / t.baseline.attempts,
    candidatePassRate: t.candidate.successes / t.candidate.attempts,
  }));
  const anyTrajectories = trajectoryInputs.some((t) => t.baseline !== null || t.candidate !== null);
  const trajectory = anyTrajectories
    ? compareTrajectories(trajectoryInputs, resolved.trajectoryChangeThreshold)
    : null;

  const summary = slaMetric === 'passAtK' ? atK : hatK;
  const label = METRIC_LABEL[slaMetric](k);
  const [low, high] = summary.ci;
  const confidence = ((1 - alpha) * 100).toFixed(0);

  let verdict: Verdict;
  let reason: string;
  if (low >= -tolerance) {
    verdict = 'pass';
    reason =
      `${label} moved by ${fmt(summary.delta)} (${confidence}% CI ${fmt(low)} to ${fmt(high)}) across ` +
      `${tasks.length} tasks; the interval rules out a drop larger than the declared tolerance of ${fmt(tolerance)}.`;
  } else if (high < -tolerance) {
    verdict = 'fail';
    reason =
      `${label} moved by ${fmt(summary.delta)} (${confidence}% CI ${fmt(low)} to ${fmt(high)}) across ` +
      `${tasks.length} tasks; the entire interval lies below -${fmt(tolerance)}, so the regression is ` +
      `larger than the margin declared acceptable.`;
  } else {
    verdict = 'inconclusive';
    reason =
      `${label} moved by ${fmt(summary.delta)} (${confidence}% CI ${fmt(low)} to ${fmt(high)}) across ` +
      `${tasks.length} tasks; the interval straddles the -${fmt(tolerance)} tolerance, so this suite ` +
      `cannot tell an acceptable change from an unacceptable one. Add tasks — more repeats of the same ` +
      `tasks will barely move it, because the task is the unit of inference.`;
  }

  const warnings: string[] = [];
  const epsilon = 1e-9;
  const divergence =
    (atK.delta > epsilon && hatK.delta < -epsilon) || (atK.delta < -epsilon && hatK.delta > epsilon);
  if (divergence) {
    warnings.push(
      `pass@${k} moved by ${fmt(atK.delta)} while pass^${k} moved by ${fmt(hatK.delta)}: the two metrics ` +
        `disagree about the direction of this change. That happens when the candidate helps tasks that ` +
        `mostly failed and destabilises tasks that mostly passed, which reads as a win on capability and ` +
        `a loss on reliability. Whichever one your users experience is the one to gate on.`,
    );
  }
  if (naivePooledPValue < alpha && summary.pValue >= alpha) {
    warnings.push(
      `A two-proportion test over all ${totalAttempts} attempts would report p=${fmt(naivePooledPValue)}, ` +
        `while the task-clustered paired test reports p=${fmt(summary.pValue)}. The attempt-level number ` +
        `assumes the ${fmt(stats.meanClusterSize)} repeats of each task are independent samples; at an ` +
        `intra-task correlation of ${fmt(stats.intraClusterCorrelation)} they are worth about ` +
        `${stats.effectiveSampleSize.toFixed(1)} independent observations, not ${totalAttempts}. Do not ` +
        `report the attempt-level number.`,
    );
  }
  if (verdict === 'pass' && high < 0 && tolerance > 0) {
    warnings.push(
      `${label} regressed by ${fmt(-summary.delta)} and the ${confidence}% interval excludes zero, so the ` +
        `drop is real; it passes only because it is smaller than the tolerance of ${fmt(tolerance)} you ` +
        `declared acceptable. Several changes like this in a row will spend the whole margin.`,
    );
  }
  const unbalanced = tasks.filter((t) => t.baseline.attempts !== t.candidate.attempts);
  if (unbalanced.length > 0) {
    const first = unbalanced[0] as PairedTask;
    warnings.push(
      `${unbalanced.length} task(s) were run a different number of times in each arm, for example ` +
        `"${first.taskId}" with ${first.baseline.attempts} baseline and ${first.candidate.attempts} ` +
        `candidate attempts. The estimators correct for that, but the arm with fewer attempts carries ` +
        `more Monte Carlo error, and if the difference came from dropping crashed runs it is not missing ` +
        `at random and the correction does not apply.`,
    );
  }
  if (trajectory !== null && trajectory.silentChanges.length > 0) {
    warnings.push(
      `${trajectory.silentChanges.length} task(s) have an unchanged pass rate but a materially different ` +
        `trajectory, for example "${(trajectory.silentChanges[0] as { taskId: string }).taskId}". An ` +
        `outcome-only diff reports these as no change. Check whether the new path costs more, calls ` +
        `different tools, or only happens to reach the same answer.`,
    );
  }

  return {
    verdict,
    reason,
    slaMetric,
    k,
    tolerance,
    passAtK: atK,
    passHatK: hatK,
    divergence,
    independence: {
      tasks: tasks.length,
      attempts: totalAttempts,
      meanAttemptsPerTask: totalAttempts / tasks.length,
      intraTaskCorrelation: stats.intraClusterCorrelation,
      designEffect: stats.designEffect,
      effectiveSampleSize: stats.effectiveSampleSize,
      naiveSampleSize: totalAttempts,
      naivePooledPValue,
    },
    perTask,
    trajectory,
    warnings,
  };
}
