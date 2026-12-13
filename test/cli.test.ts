import { describe, expect, it } from 'vitest';
import { EXIT_CODES, runCli, type CliIo } from '../src/cli.js';
import { formatMarkdown, gate, type GateReport } from '../src/index.js';

interface Record_ {
  taskId: string;
  passed: boolean;
  messages?: unknown[];
}

function runs(taskId: string, attempts: number, successes: number, tools?: string[]): Record_[] {
  return Array.from({ length: attempts }, (_, i) => {
    const record: Record_ = { taskId, passed: i < successes };
    if (tools) {
      record.messages = tools.map((name) => ({ role: 'assistant', content: [{ type: 'tool_use', name }] }));
    }
    return record;
  });
}

function suite(candidateSuccesses: number, candidateTools = ['read', 'answer']): Record<string, string> {
  const baseline: Record_[] = [];
  const candidate: Record_[] = [];
  for (let i = 0; i < 12; i++) {
    baseline.push(...runs(`task-${i}`, 10, 10, ['read', 'answer']));
    candidate.push(...runs(`task-${i}`, 10, candidateSuccesses, candidateTools));
  }
  return {
    'base.jsonl': baseline.map((r) => JSON.stringify(r)).join('\n'),
    'cand.json': JSON.stringify(candidate),
  };
}

function harness(files: Record<string, string>) {
  const out: string[] = [];
  const err: string[] = [];
  const written: Record<string, string> = {};
  const io: CliIo = {
    stdout: (text) => void out.push(text),
    stderr: (text) => void err.push(text),
    readFile: (path) => {
      const text = files[path];
      if (text === undefined) throw new Error(`ENOENT: no such file or directory, open '${path}'`);
      return text;
    },
    writeFile: (path, text) => {
      written[path] = text;
    },
  };
  return { io, written, out: () => out.join(''), err: () => err.join('') };
}

const ARGS = ['--baseline', 'base.jsonl', '--candidate', 'cand.json', '--k', '5', '--sla-metric', 'passHatK', '--tolerance', '0.05', '--seed', '42', '--resamples', '400'];

describe('cli exit codes', () => {
  it('exits 0 on pass and prints the reason', () => {
    const h = harness(suite(10));
    expect(runCli(ARGS, h.io)).toBe(EXIT_CODES.pass);
    expect(h.out()).toMatch(/^PASS: /);
    expect(h.err()).toBe('');
  });

  it('exits 1 on fail', () => {
    const h = harness(suite(6));
    expect(runCli(ARGS, h.io)).toBe(EXIT_CODES.fail);
    expect(h.out()).toMatch(/^FAIL: /);
  });

  it('gives inconclusive its own exit code, and 0 only when asked', () => {
    const files = suite(10);
    const flaky = [...runs('task-0', 10, 5), ...runs('task-1', 10, 5), ...runs('task-2', 10, 10)];
    files['base.jsonl'] = JSON.stringify(flaky);
    files['cand.json'] = JSON.stringify(flaky);
    const args = [...ARGS.slice(0, 8), '--tolerance', '0', '--seed', '42', '--resamples', '400'];
    const strict = harness(files);
    expect(runCli(args, strict.io)).toBe(EXIT_CODES.inconclusive);
    expect(strict.out()).toMatch(/^INCONCLUSIVE: /);
    const lenient = harness(files);
    expect(runCli([...args, '--allow-inconclusive'], lenient.io)).toBe(EXIT_CODES.pass);
    expect(lenient.out()).toMatch(/^INCONCLUSIVE: /);
  });

  it('exits 3 with the gate explanation when a required decision is missing', () => {
    const h = harness(suite(10));
    const withoutSla = ARGS.filter((arg) => arg !== '--sla-metric' && arg !== 'passHatK');
    expect(runCli(withoutSla, h.io)).toBe(EXIT_CODES.error);
    expect(h.err()).toMatch(/\[badConfig\].*slaMetric must be/);
    expect(h.out()).toBe('');
  });

  it('exits 3 on an unreadable file, an unknown flag, a non-numeric number and a missing arm', () => {
    const cases: string[][] = [
      [...ARGS.slice(0, 1), 'nope.jsonl', ...ARGS.slice(2)],
      [...ARGS, '--tolerence', '0.1'],
      [...ARGS.slice(0, 4), '--k', 'five', ...ARGS.slice(6)],
      ARGS.slice(2),
      [...ARGS, '--format', 'html'],
    ];
    for (const args of cases) {
      const h = harness(suite(10));
      expect(runCli(args, h.io)).toBe(EXIT_CODES.error);
      expect(h.err()).toMatch(/^agent-regression-gate: error/);
    }
  });

  it('never reports a malformed arm as a verdict', () => {
    const files = suite(10);
    files['cand.json'] = files['cand.json']!.slice(0, 200);
    const h = harness(files);
    expect(runCli(ARGS, h.io)).toBe(EXIT_CODES.error);
    expect(h.err()).toMatch(/\[malformed\].*cand\.json is not valid JSON/);
  });

  it('prints usage for --help', () => {
    const h = harness({});
    expect(runCli(['--help'], h.io)).toBe(0);
    expect(h.out()).toMatch(/--sla-metric/);
  });
});

describe('cli output', () => {
  it('emits the same report as the library for --format json and --report', () => {
    const h = harness(suite(6, ['read', 'write', 'write', 'answer']));
    expect(runCli([...ARGS, '--format', 'json', '--report', 'out.json'], h.io)).toBe(EXIT_CODES.fail);
    const report = JSON.parse(h.out()) as GateReport;
    expect(report.verdict).toBe('fail');
    expect(report.trajectory?.newTools).toEqual(['write']);
    expect(report.perTask).toHaveLength(12);
    expect(JSON.parse(h.written['out.json']!)).toEqual(report);
  });

  it('is deterministic for a fixed seed', () => {
    const a = harness(suite(8));
    const b = harness(suite(8));
    runCli([...ARGS, '--format', 'json'], a.io);
    runCli([...ARGS, '--format', 'json'], b.io);
    expect(a.out()).toBe(b.out());
  });

  it('renders markdown with the verdict, both metrics, dropped tasks and warnings', () => {
    const h = harness(suite(6, ['read', 'write', 'write', 'answer']));
    runCli([...ARGS, '--format', 'markdown'], h.io);
    const md = h.out();
    expect(md).toMatch(/^## Agent regression gate: FAIL\n/);
    expect(md).toContain('| pass@5 |');
    expect(md).toContain('| pass^5 (SLA) |');
    expect(md).toContain('### Tasks that dropped on the SLA metric (12)');
    expect(md).toContain('2 more in the JSON report.');
    expect(md).toContain('New tools: write');
  });
});

describe('formatMarkdown', () => {
  it('escapes task ids that would break the table and omits empty sections', () => {
    const arm = (successes: number) => [
      ...runs('a|b', 5, successes).map(({ taskId, passed }) => ({ taskId, passed })),
      ...runs('c', 5, 5).map(({ taskId, passed }) => ({ taskId, passed })),
    ];
    const options = { k: 5, slaMetric: 'passAtK' as const, tolerance: 0.05, seed: 1, resamples: 200 };
    const dropped = formatMarkdown(gate({ baseline: arm(5), candidate: arm(0) }, options));
    expect(dropped).toContain('| a\\|b | 5/5 | 0/5 | -1.0000 |');
    expect(dropped).toContain('| pass@5 (SLA) |');
    const same = formatMarkdown(gate({ baseline: arm(5), candidate: arm(5) }, options));
    expect(same).not.toContain('### Tasks that dropped');
    expect(same).not.toContain('### Trajectories');
  });
});
