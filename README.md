# agent-regression-gate

Decide whether an agent change actually regressed, using the task as the unit of inference and reporting pass^k next to pass@k.

```ts
import { gate } from 'agent-regression-gate';

const report = gate(
  { baseline: baselineAttempts, candidate: candidateAttempts },
  {
    k: 5,                    // attempts the SLA is written over
    slaMetric: 'passHatK',   // required — pass^5, "all five work"
    tolerance: 0.02,         // required — a two-point drop is shippable
    seed: 42,                // required — the verdict has to reproduce
  },
);

report.verdict;   // 'pass' | 'fail' | 'inconclusive'
report.reason;    // "pass^5 moved by -0.3889 (95% CI -0.5261 to -0.1458) across 16 tasks; ..."
report.warnings;  // divergence between metrics, clustering, silent trajectory changes
```

An `Attempt` is `{ taskId, passed, trajectory? }`. Attempts sharing a `taskId` are repeats of the same task.

## 400 rows, 80 samples

You run 80 tasks five times each, put 400 baseline rows next to 400 candidate rows, and run a two-proportion test. The test believes it has 400 independent samples per arm. It has 80.

A task's difficulty is common to all five of its attempts. The five outcomes move together, and at the limit the task is either doable by this agent or it is not, so the four repeats after the first carry no information whatsoever. Pooling them anyway shrinks the standard error by roughly the square root of the design effect, and the design effect is `1 + (k - 1) * ICC`, which at ICC near 1 and k of 5 is 5.

Concretely, with eight tasks run ten times each and outcomes constant inside a task:

| | baseline | candidate |
|---|---|---|
| tasks passing | 4 of 8 | 6 of 8 |
| attempts passing | 40 of 80 | 60 of 80 |

Two tasks flipped. The attempt-pooled test reports **p = 0.0011**. The paired test with the task as the unit reports **p = 0.5**: because two out of four coin flips land the same way half the time, and two tasks is all the evidence there is. The first number is what gets pasted into the pull request.

This module never resamples attempts as if they were independent. The confidence interval comes from a cluster bootstrap that draws **tasks** with replacement and then redraws that task's attempts inside each arm, so both the between-task and the Monte Carlo variance are priced. The p-value comes from a paired randomization test whose permutation unit is the task: under the null the two arm labels on a given task are exchangeable, swapping them negates that task's delta exactly, and the reference distribution is the 2^T sign assignments. For 16 tasks or fewer every assignment is enumerated, so the p-value is exact rather than sampled.

The report also carries the number that quantifies the gap:

```ts
report.independence;
// { tasks: 8, attempts: 160, intraTaskCorrelation: 1, designEffect: 10,
//   effectiveSampleSize: 16, naiveSampleSize: 160, naivePooledPValue: 0.00109 }
```

`pooledAttemptPValue` is exported, and the gate refuses to decide anything with it. It exists so the report can print the wrong number beside the right one and say which is which.

## pass@k is a capability number. Your SLA is not.

`pass@k` is P(at least one of k attempts succeeds). `pass^k` is P(all k succeed). Both are estimated here without bias, by drawing k of the n attempts you actually ran, as `1 - C(n-c, k)/C(n, k)` and `C(c, k)/C(n, k)`. Neither is `1 - (1 - c/n)^k`, which is biased downward exactly where it matters: a task that passed once in ten reads as pass@5 of 0.41 under the plug-in and 0.50 under the unbiased estimator.

They are different functions of the same data, and a change can move them in opposite directions:

| task | baseline | candidate | Δ pass@5 | Δ pass^5 |
|---|---|---|---|---|
| reliable | 10/10 | 8/10 | 0.000 | -0.778 |
| hopeless | 0/10 | 2/10 | +0.778 | 0.000 |

Eight of each is a suite where pass@5 rises by 0.389 and pass^5 falls by 0.389. Gate on `passAtK` and the verdict is `pass` with a 95% interval of [0.146, 0.531]. Gate on `passHatK`, same run, same seed, and the verdict is `fail` with [-0.526, -0.146]. If every run reaches a user, the second one is the truth and the first is a shipped outage.

So `slaMetric` has no default. The report always carries both metrics and sets `divergence: true` when they disagree, but the number the verdict reads is a product decision and the caller makes it.

## `inconclusive` is a verdict

The gate is a non-inferiority test, not a significance test. "We did not reach p < 0.05" is not evidence that nothing broke: on 40 tasks it is what you will get whether or not something broke. So `tolerance` is required, and the decision is read off the interval:

- `pass` when the lower bound is at or above `-tolerance`: a drop worse than the margin has been ruled out.
- `fail` when the upper bound is below `-tolerance`: a drop worse than the margin has been established.
- `inconclusive` otherwise: the interval straddles the margin and this suite cannot tell the two apart.

Identical arms with six flaky tasks and `tolerance: 0` come back `inconclusive`, not `pass`. The delta is exactly zero and the interval still spans a real regression. The fix is more tasks, which the reason string says, because more repeats of the same tasks will barely move it.

## Trajectory deltas, for the regressions that leave the pass rate alone

A change can hold every outcome constant and still be a regression: the same task now takes eleven steps instead of four, or reaches the answer through a tool that writes instead of one that reads. On the axis an outcome diff measures, there is no change.

Each task's arms are reduced to a modal trajectory: ties broken on content rather than on log order, so the report does not move when nothing about the run did, and compared with a length-normalized edit distance. Tasks whose pass rate is identical and whose trajectory is not come back in `trajectory.silentChanges`, with the tools that appeared and disappeared. This is a diagnostic and never moves the verdict.

## From the transcripts you already have

Nobody logs `trajectory: string[]`. What is on disk is the transcript, so the trajectory can be read straight from it:

```ts
import { gate, parseAttempts, trajectoryFromMessages } from 'agent-regression-gate';

trajectoryFromMessages(messages);   // ['lookup_order', 'check_policy', 'issue_refund']

const report = gate(
  { baseline: parseAttempts(baselineJsonl), candidate: parseAttempts(candidateJsonl) },
  options,
);
```

`trajectoryFromMessages` returns the tool names the model called, in order, from any of:

| source | what is read |
|---|---|
| Anthropic Messages API | `tool_use`, `server_tool_use` and `mcp_tool_use` blocks on assistant turns |
| OpenAI Chat Completions | `tool_calls[].function.name`, custom tools, the legacy `function_call` |
| OpenAI Responses API | `function_call` and `mcp_call` items by name, built-in `*_call` items by type |
| Vercel AI SDK | `tool-call` parts by `toolName` |

Text, thinking, tool results and user turns are skipped: only what the model chose to do is a step. A tool call with no name throws, because dropping it shortens the trajectory and labelling it `undefined` merges every unnamed call into one tool.

`parseAttempts` takes a JSON array or JSONL, one record per attempt, with `taskId` or `task_id`, `passed`, and either `trajectory` or `messages`. It does not coerce `passed`. A record carrying both a trajectory and a transcript is refused, and so is a line that fails to parse, with its line number: a truncated log compares a suite to a prefix of itself.

## As a CI step

The package installs an `agent-regression-gate` binary: two files in, a verdict out, and an exit code the pipeline can branch on.

```bash
npx agent-regression-gate \
  --baseline evals/main.jsonl --candidate evals/pr.jsonl \
  --k 5 --sla-metric passHatK --tolerance 0.02 --seed 42 \
  --format markdown --report gate.json >> "$GITHUB_STEP_SUMMARY"
```

| exit code | meaning |
|---|---|
| 0 | `pass` |
| 1 | `fail` |
| 2 | `inconclusive` |
| 3 | bad input or usage, with the `GateError` code and explanation on stderr |

`inconclusive` has its own code for the reason it has its own verdict. Folding it into 0 turns "this suite cannot tell" into a green check, and folding it into 1 teaches people to re-run until it passes. `--allow-inconclusive` exits 0 for it and still prints the verdict, so a pipeline that chooses not to block has said so in its own config.

The four required options of `gate` are required flags here too and have no defaults. `--format` is `text`, `markdown` or `json`; `--report` writes the full JSON report to a file whatever the format. `formatMarkdown(report)` is exported for posting the same summary as a pull request comment.

There is a runnable pair of arms in `examples/`, six support tasks logged as Anthropic transcripts, where the candidate keeps one refund task at 5 of 5 while swapping `check_policy` for `update_crm`:

```bash
npm run build
node dist/bin.js --baseline examples/baseline.jsonl --candidate examples/candidate.jsonl \
  --k 5 --sla-metric passHatK --tolerance 0.02 --seed 42 --format markdown
```

## What it refuses

Every one of these throws a `GateError` with a code and a full explanation rather than picking a plausible interpretation:

- A task that ran in one arm only. Dropping it redefines what the delta estimates; keeping it compares two different suites.
- Fewer than `k` attempts on any task in either arm. Both estimators draw k of the n you ran and neither is defined below that; extrapolating from three runs to a five-run guarantee is the overclaim the module exists to prevent.
- A suite with one task. The permutation test then has two outcomes and cannot go below p = 0.5 however many times you repeat that task.
- A task with trajectories on some attempts and not others. Filling the gaps with `[]` moves the mean step count on its own; dropping those attempts makes the trajectory summary describe a different subset than the pass rate beside it.
- A non-boolean `passed`. Truthiness would score the string `"false"` as a pass.
- A missing `slaMetric`, `tolerance`, or `seed`.

## Known limitations

**Pairing is at the task level, not the attempt level.** Attempt *i* of the baseline is not assumed to correspond to attempt *i* of the candidate, because in most harnesses it does not: seeds, sampling temperature and tool latency all differ. If your harness does fix seeds so that attempts line up across arms, a seed-paired analysis would be strictly more powerful, and this module does not do one.

**The bootstrap interval and the permutation p-value can disagree at small task counts.** They answer different questions: the interval is about the size of the effect, the p-value about a sharp null of no effect at all. With five tasks moving, the exact permutation test cannot produce anything below 2/2^5 = 0.0625 no matter how large the effect is, while the interval may still exclude the tolerance. The verdict reads the interval; the p-value is reported for context.

**Percentile bootstrap, not BCa.** The interval is not corrected for bias or skew. `pass^k` is heavily skewed near 0 and 1, so coverage on suites where most tasks sit at the extremes is approximate rather than nominal.

**The intra-task correlation is a single suite-level number.** It comes from a one-way ANOVA with `(task, arm)` as the cluster and describes the suite as a whole. It does not tell you which tasks are flaky, and it is unstable when tasks were run very different numbers of times.

**Outcomes are binary.** Partial credit, graded rubrics and cost or latency regressions have to be turned into a pass/fail decision before they get here. Where you put that threshold changes the answer, and this module has no view on it.

**Trajectory comparison is O(a × b) per task** and reduces each arm to one modal sequence, which throws away the spread. Two arms with wildly different but equally common paths compare as a single pair.

## Test

```bash
npm install
npm test   # 111 tests: estimators against exhaustive enumeration, clustering, divergence, refusals, transcript adapters, CLI exit codes
```

## License

MIT
