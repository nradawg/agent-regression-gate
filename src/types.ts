/**
 * The records a harness produces, the decisions a caller must declare, and
 * the shape of the report that comes back.
 */

/** One execution of one task under one arm. */
export interface Attempt {
  /** Attempts sharing a `taskId` are repeats of the same task. */
  taskId: string;
  passed: boolean;
  /**
   * Ordered step labels for this attempt: tool names, action ids, whatever
   * your harness logs.
   *
   * `undefined` means no trajectory was recorded. `[]` means one was recorded
   * and the agent took no steps. Those are different facts, so a task whose
   * attempts mix the two is rejected rather than guessed at.
   */
  trajectory?: string[];
}

export interface GateInput {
  baseline: Attempt[];
  candidate: Attempt[];
}

/**
 * Which number the product's SLA is actually written against.
 *
 * `passAtK` is P(at least one of k attempts succeeds): a capability number,
 * right when a human or a retry loop gets to take the best of k.
 *
 * `passHatK` is P(all k attempts succeed): a reliability number, right when
 * every run is user-visible and one failure is a failure.
 *
 * There is no default. The two move in opposite directions under exactly the
 * kind of change teams ship — one that helps hopeless tasks a little and
 * makes reliable tasks flaky — so picking one on the caller's behalf is
 * picking the verdict on the caller's behalf.
 */
export type SlaMetric = 'passAtK' | 'passHatK';

/**
 * `pass` means a regression larger than `tolerance` has been ruled out.
 * `fail` means one has been established. `inconclusive` means the data cannot
 * tell those apart, which is not the same as `pass` and is never reported as
 * one.
 */
export type Verdict = 'pass' | 'fail' | 'inconclusive';

export type GateErrorCode =
  | 'badConfig'
  | 'malformed'
  | 'unpaired'
  | 'insufficientAttempts'
  | 'insufficientTasks'
  | 'inconsistentTrajectories'
  | 'trajectoryTooLong'
  | 'internal';

export class GateError extends Error {
  constructor(
    message: string,
    readonly code: GateErrorCode,
  ) {
    super(message);
    this.name = 'GateError';
  }
}

export interface GateOptions {
  /** Attempts per task the SLA is written over. Every task needs at least k attempts in both arms. */
  k: number;
  /** Required. See {@link SlaMetric}. */
  slaMetric: SlaMetric;
  /**
   * Required. How much of a drop in the SLA metric is acceptable, as an
   * absolute probability (0.02 = two points).
   *
   * A gate with no declared margin can only ever answer "the data did not
   * reach significance", which twenty tasks will never do and which is not an
   * answer about the product.
   */
  tolerance: number;
  /**
   * Required. Seeds the bootstrap and the permutation test.
   *
   * A gate that returns a different verdict when you re-run it is not a gate,
   * so there is no implicit randomness anywhere in this module.
   */
  seed: number;
  /** Two-sided error rate for the confidence interval. Default 0.05. */
  alpha?: number;
  /** Bootstrap and permutation draws. Default 2000, minimum 200. */
  resamples?: number;
  /**
   * Normalized edit distance above which a task's trajectory counts as
   * changed. Default 0.2. Diagnostic only: it never moves the verdict.
   */
  trajectoryChangeThreshold?: number;
  /** Refuse trajectories longer than this many steps. Default 2000. */
  maxTrajectorySteps?: number;
}

export interface ArmSummary {
  attempts: number;
  successes: number;
  passAtK: number;
  passHatK: number;
}

export interface TaskComparison {
  taskId: string;
  baseline: ArmSummary;
  candidate: ArmSummary;
  deltaPassAtK: number;
  deltaPassHatK: number;
}

export interface MetricSummary {
  /** Mean over tasks of the per-task estimate. Tasks are weighted equally. */
  baseline: number;
  candidate: number;
  /** candidate minus baseline; negative is a regression. */
  delta: number;
  /** Percentile interval from the task-clustered bootstrap, at 1 - alpha. */
  ci: [number, number];
  /** Two-sided p from the paired sign-flip test, with the task as the unit. */
  pValue: number;
  /** True when every sign assignment was enumerated rather than sampled. */
  exactPermutation: boolean;
}

export interface IndependenceReport {
  tasks: number;
  /** Total across both arms. */
  attempts: number;
  /** Across both arms, so a suite run ten times per arm reports 20. */
  meanAttemptsPerTask: number;
  /**
   * Correlation between repeats of the same task within one arm, from a
   * one-way ANOVA with (task, arm) as the cluster. Near 1 means repeats carry
   * almost no information beyond the first.
   */
  intraTaskCorrelation: number;
  /** 1 + (meanClusterSize - 1) * intraTaskCorrelation. */
  designEffect: number;
  /** attempts / designEffect: how many independent observations you really have. */
  effectiveSampleSize: number;
  /** attempts: what an attempt-level test would have used. */
  naiveSampleSize: number;
  /** The p-value an attempt-level two-proportion test would have printed. Wrong on purpose; see {@link pooledAttemptPValue}. */
  naivePooledPValue: number;
}

export interface TrajectoryDelta {
  taskId: string;
  /** Mean steps per attempt. */
  baselineSteps: number;
  candidateSteps: number;
  /** Normalized edit distance between the two arms' most common trajectories. */
  modalDistance: number;
  /** Tools the candidate uses on this task and the baseline never did. */
  newTools: string[];
  droppedTools: string[];
  /** True when both arms passed the task at the same rate. */
  outcomeUnchanged: boolean;
}

export interface TrajectoryReport {
  tasksCompared: number;
  /** Tasks with no trajectories recorded in one or both arms. */
  tasksSkipped: number;
  /** Mean over compared tasks of (candidate steps - baseline steps). */
  meanStepDelta: number;
  changed: TrajectoryDelta[];
  /**
   * Tasks whose pass rate did not move at all but whose trajectory did. These
   * are the ones an outcome-only diff reports as "no change".
   */
  silentChanges: TrajectoryDelta[];
  newTools: string[];
  droppedTools: string[];
}

export interface GateReport {
  verdict: Verdict;
  /** One sentence naming the numbers the verdict came from. */
  reason: string;
  slaMetric: SlaMetric;
  k: number;
  tolerance: number;
  passAtK: MetricSummary;
  passHatK: MetricSummary;
  /** True when pass@k and pass^k moved in opposite directions. */
  divergence: boolean;
  independence: IndependenceReport;
  perTask: TaskComparison[];
  trajectory: TrajectoryReport | null;
  warnings: string[];
}
