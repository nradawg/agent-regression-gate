import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { parseAttempts } from './adapters.js';
import { gate } from './index.js';
import { formatMarkdown } from './format.js';
import { GateError, type GateOptions, type GateReport } from './types.js';

/**
 * The gate as a CI step: two files in, a verdict out, and an exit code a
 * pipeline can branch on.
 *
 * `inconclusive` gets its own exit code. Folding it into 0 turns "this suite
 * cannot tell" into a green check, and folding it into 1 trains people to
 * re-run until it passes. A pipeline that wants either has to say so.
 */

export const EXIT_CODES = { pass: 0, fail: 1, inconclusive: 2, error: 3 } as const;

export interface CliIo {
  stdout: (text: string) => void;
  stderr: (text: string) => void;
  readFile: (path: string) => string;
  writeFile: (path: string, text: string) => void;
}

const defaultIo: CliIo = {
  stdout: (text) => void process.stdout.write(text),
  stderr: (text) => void process.stderr.write(text),
  readFile: (path) => readFileSync(path, 'utf8'),
  writeFile: (path, text) => writeFileSync(path, text),
};

export const USAGE = `agent-regression-gate --baseline <file> --candidate <file> --k <n> --sla-metric <passAtK|passHatK> --tolerance <p> --seed <n>

Each file is one arm: a JSON array or JSONL, one record per attempt.
  {"taskId": "refund-17", "passed": true, "trajectory": ["search", "refund"]}
  {"task_id": "refund-17", "passed": false, "messages": [ ...Anthropic or OpenAI transcript... ]}

Required
  --baseline <file>       attempts from the version in production
  --candidate <file>      attempts from the change under review
  --k <n>                 attempts the SLA is written over
  --sla-metric <metric>   passHatK (all k work) or passAtK (one of k works)
  --tolerance <p>         acceptable drop in the SLA metric, 0.02 = two points
  --seed <n>              integer seed, so the verdict reproduces

Optional
  --alpha <p>             two-sided error rate of the interval (default 0.05)
  --resamples <n>         bootstrap and permutation draws (default 2000)
  --format <kind>         text (default), markdown, or json
  --report <file>         also write the full JSON report to this file
  --allow-inconclusive    exit 0 instead of 2 when the verdict is inconclusive
  --help

Exit codes: 0 pass, 1 fail, 2 inconclusive, 3 bad input or usage.
`;

function formatText(report: GateReport): string {
  const lines = [`${report.verdict.toUpperCase()}: ${report.reason}`];
  for (const warning of report.warnings) lines.push(`warning: ${warning}`);
  return lines.join('\n') + '\n';
}

function numberFlag(value: string | undefined, flag: string): number | undefined {
  if (value === undefined) return undefined;
  const parsed = Number(value);
  if (value.trim() === '' || Number.isNaN(parsed)) {
    throw new GateError(`--${flag} takes a number, but got ${JSON.stringify(value)}.`, 'badConfig');
  }
  return parsed;
}

/** Run the gate from argv (without the node and script entries). Returns the exit code and never throws. */
export function runCli(argv: readonly string[], io: CliIo = defaultIo): number {
  try {
    const { values } = parseArgs({
      args: [...argv],
      options: {
        baseline: { type: 'string' },
        candidate: { type: 'string' },
        k: { type: 'string' },
        'sla-metric': { type: 'string' },
        tolerance: { type: 'string' },
        seed: { type: 'string' },
        alpha: { type: 'string' },
        resamples: { type: 'string' },
        format: { type: 'string', default: 'text' },
        report: { type: 'string' },
        'allow-inconclusive': { type: 'boolean', default: false },
        help: { type: 'boolean', short: 'h', default: false },
      },
      strict: true,
      allowPositionals: false,
    });
    if (values.help) {
      io.stdout(USAGE);
      return EXIT_CODES.pass;
    }
    const format = values.format;
    if (format !== 'text' && format !== 'markdown' && format !== 'json') {
      throw new GateError(
        `--format must be text, markdown or json, but got ${JSON.stringify(format)}.`,
        'badConfig',
      );
    }
    for (const flag of ['baseline', 'candidate'] as const) {
      if (values[flag] === undefined) {
        throw new GateError(
          `--${flag} is required. The gate compares two arms run on the same tasks, and it reads ` +
            `each from its own file.`,
          'badConfig',
        );
      }
    }

    // Missing required numbers are left undefined on purpose: gate() already
    // explains why each one has no default, and it should say so here too.
    const options = {
      k: numberFlag(values.k, 'k'),
      slaMetric: values['sla-metric'],
      tolerance: numberFlag(values.tolerance, 'tolerance'),
      seed: numberFlag(values.seed, 'seed'),
    } as GateOptions;
    const alpha = numberFlag(values.alpha, 'alpha');
    if (alpha !== undefined) options.alpha = alpha;
    const resamples = numberFlag(values.resamples, 'resamples');
    if (resamples !== undefined) options.resamples = resamples;

    const baselinePath = values.baseline as string;
    const candidatePath = values.candidate as string;
    const report = gate(
      {
        baseline: parseAttempts(io.readFile(baselinePath), baselinePath),
        candidate: parseAttempts(io.readFile(candidatePath), candidatePath),
      },
      options,
    );

    if (values.report !== undefined) io.writeFile(values.report, JSON.stringify(report, null, 2) + '\n');
    if (format === 'json') io.stdout(JSON.stringify(report, null, 2) + '\n');
    else if (format === 'markdown') io.stdout(formatMarkdown(report));
    else io.stdout(formatText(report));

    if (report.verdict === 'inconclusive' && values['allow-inconclusive']) return EXIT_CODES.pass;
    return EXIT_CODES[report.verdict];
  } catch (error) {
    const code = error instanceof GateError ? ` [${error.code}]` : '';
    io.stderr(`agent-regression-gate: error${code}: ${(error as Error).message}\n`);
    io.stderr('Run with --help for the flags.\n');
    return EXIT_CODES.error;
  }
}
