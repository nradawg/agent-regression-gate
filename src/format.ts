import type { GateReport, MetricSummary } from './types.js';

const fmt = (x: number): string => x.toFixed(4);
const signed = (x: number): string => (x > 0 ? '+' : '') + fmt(x);
const cell = (text: string): string => text.replace(/\|/g, '\\|').replace(/\r?\n/g, ' ');

function metricRow(label: string, m: MetricSummary): string {
  return `| ${label} | ${fmt(m.baseline)} | ${fmt(m.candidate)} | ${signed(m.delta)} | ${signed(m.ci[0])} to ${signed(m.ci[1])} | ${fmt(m.pValue)}${m.exactPermutation ? ' (exact)' : ''} |`;
}

/** A report a reviewer can read in a pull request or a job summary. */
export function formatMarkdown(report: GateReport, maxTasks = 10): string {
  const sla = report.slaMetric;
  const mark = (metric: 'passAtK' | 'passHatK'): string => (metric === sla ? ' (SLA)' : '');
  const lines: string[] = [
    `## Agent regression gate: ${report.verdict.toUpperCase()}`,
    '',
    report.reason,
    '',
    '| metric | baseline | candidate | delta | interval | p |',
    '|---|---|---|---|---|---|',
    metricRow(`pass@${report.k}${mark('passAtK')}`, report.passAtK),
    metricRow(`pass^${report.k}${mark('passHatK')}`, report.passHatK),
    '',
    `${report.independence.tasks} tasks, ${report.independence.attempts} attempts across both arms. ` +
      `Intra-task correlation ${fmt(report.independence.intraTaskCorrelation)}, so the effective sample ` +
      `size is ${report.independence.effectiveSampleSize.toFixed(1)}, not ${report.independence.naiveSampleSize}.`,
  ];

  const key = sla === 'passAtK' ? 'deltaPassAtK' : 'deltaPassHatK';
  const dropped = report.perTask
    .filter((task) => task[key] < 0)
    .sort((a, b) => a[key] - b[key] || (a.taskId < b.taskId ? -1 : 1));
  if (dropped.length > 0) {
    lines.push('', `### Tasks that dropped on the SLA metric (${dropped.length})`, '');
    lines.push('| task | baseline | candidate | delta |', '|---|---|---|---|');
    for (const task of dropped.slice(0, maxTasks)) {
      lines.push(
        `| ${cell(task.taskId)} | ${task.baseline.successes}/${task.baseline.attempts} | ` +
          `${task.candidate.successes}/${task.candidate.attempts} | ${signed(task[key])} |`,
      );
    }
    if (dropped.length > maxTasks) lines.push('', `${dropped.length - maxTasks} more in the JSON report.`);
  }

  const trajectory = report.trajectory;
  if (trajectory !== null && trajectory.changed.length > 0) {
    lines.push(
      '',
      '### Trajectories',
      '',
      `${trajectory.changed.length} of ${trajectory.tasksCompared} tasks changed path, ` +
        `${trajectory.silentChanges.length} of them with an unchanged pass rate. ` +
        `Mean step delta ${signed(trajectory.meanStepDelta)}.`,
    );
    if (trajectory.newTools.length > 0) lines.push('', `New tools: ${trajectory.newTools.map(cell).join(', ')}`);
    if (trajectory.droppedTools.length > 0) {
      lines.push('', `Dropped tools: ${trajectory.droppedTools.map(cell).join(', ')}`);
    }
  }

  if (report.warnings.length > 0) {
    lines.push('', '### Warnings', '');
    for (const warning of report.warnings) lines.push(`- ${warning}`);
  }
  return lines.join('\n') + '\n';
}
