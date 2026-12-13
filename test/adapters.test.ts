import { describe, expect, it } from 'vitest';
import {
  attemptFromRecord,
  gate,
  GateError,
  parseAttempts,
  trajectoryFromMessages,
} from '../src/index.js';

function codeOf(fn: () => unknown): string {
  try {
    fn();
  } catch (error) {
    if (error instanceof GateError) return error.code;
    throw error;
  }
  throw new Error('expected a GateError');
}

describe('trajectoryFromMessages', () => {
  it('reads Anthropic tool_use blocks in order and ignores text, thinking and tool results', () => {
    const messages = [
      { role: 'user', content: 'Refund order 17.' },
      {
        role: 'assistant',
        content: [
          { type: 'thinking', thinking: 'Look it up first.' },
          { type: 'text', text: 'Checking.' },
          { type: 'tool_use', id: 'toolu_1', name: 'lookup_order', input: { id: 17 } },
          { type: 'tool_use', id: 'toolu_2', name: 'check_policy', input: {} },
        ],
      },
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'toolu_1', content: 'ok' },
          { type: 'tool_result', tool_use_id: 'toolu_2', content: 'ok', is_error: true },
        ],
      },
      { role: 'assistant', content: [{ type: 'server_tool_use', id: 'srv_1', name: 'web_search', input: {} }] },
      { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_3', name: 'issue_refund', input: {} }] },
      { role: 'assistant', content: 'Done.' },
    ];
    expect(trajectoryFromMessages(messages)).toEqual([
      'lookup_order',
      'check_policy',
      'web_search',
      'issue_refund',
    ]);
  });

  it('reads OpenAI chat tool_calls, custom tools and the legacy function_call', () => {
    const messages = [
      { role: 'system', content: 'You are a support agent.' },
      {
        role: 'assistant',
        content: null,
        tool_calls: [
          { id: 'call_1', type: 'function', function: { name: 'lookup_order', arguments: '{}' } },
          { id: 'call_2', type: 'custom', custom: { name: 'run_sql', input: 'select 1' } },
        ],
      },
      { role: 'tool', tool_call_id: 'call_1', content: 'ok' },
      { role: 'assistant', content: null, function_call: { name: 'issue_refund', arguments: '{}' } },
    ];
    expect(trajectoryFromMessages(messages)).toEqual(['lookup_order', 'run_sql', 'issue_refund']);
  });

  it('reads OpenAI Responses items, naming built-in tools by their type', () => {
    const items = [
      { type: 'reasoning', summary: [] },
      { type: 'web_search_call', id: 'ws_1', status: 'completed' },
      { type: 'function_call', call_id: 'c1', name: 'lookup_order', arguments: '{}' },
      { type: 'function_call_output', call_id: 'c1', output: 'ok' },
      { type: 'mcp_call', name: 'crm.update', server_label: 'crm' },
      { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Done.' }] },
    ];
    expect(trajectoryFromMessages(items)).toEqual(['web_search', 'lookup_order', 'crm.update']);
  });

  it('reads Vercel AI SDK tool-call parts', () => {
    const messages = [
      { role: 'assistant', content: [{ type: 'tool-call', toolCallId: 't1', toolName: 'lookup_order', input: {} }] },
      { role: 'tool', content: [{ type: 'tool-result', toolCallId: 't1', toolName: 'lookup_order', output: 'ok' }] },
    ];
    expect(trajectoryFromMessages(messages)).toEqual(['lookup_order']);
  });

  it('returns an empty trajectory, not undefined, when the model called nothing', () => {
    expect(trajectoryFromMessages([{ role: 'user', content: 'hi' }, { role: 'assistant', content: 'hello' }])).toEqual([]);
    expect(trajectoryFromMessages([])).toEqual([]);
  });

  it('does not count a tool call a user message merely quotes', () => {
    const messages = [{ role: 'user', content: [{ type: 'tool_use', name: 'delete_everything' }] }];
    expect(trajectoryFromMessages(messages)).toEqual([]);
  });

  it('refuses a tool call with no name rather than dropping or mislabelling it', () => {
    expect(codeOf(() => trajectoryFromMessages([{ role: 'assistant', content: [{ type: 'tool_use', id: 'x' }] }]))).toBe('malformed');
    expect(codeOf(() => trajectoryFromMessages([{ role: 'assistant', tool_calls: [{ function: {} }] }]))).toBe('malformed');
    expect(codeOf(() => trajectoryFromMessages([{ type: 'function_call', name: '' }]))).toBe('malformed');
  });

  it('refuses a transcript that is not an array of objects', () => {
    expect(codeOf(() => trajectoryFromMessages('lookup_order' as unknown as unknown[]))).toBe('malformed');
    expect(codeOf(() => trajectoryFromMessages([null]))).toBe('malformed');
  });
});

describe('attemptFromRecord', () => {
  it('accepts task_id and reduces messages to a trajectory', () => {
    const attempt = attemptFromRecord({
      task_id: 'refund-17',
      passed: true,
      messages: [{ role: 'assistant', content: [{ type: 'tool_use', name: 'lookup_order' }] }],
    });
    expect(attempt).toEqual({ taskId: 'refund-17', passed: true, trajectory: ['lookup_order'] });
  });

  it('leaves trajectory undefined when none was recorded', () => {
    expect(attemptFromRecord({ taskId: 'a', passed: false })).toEqual({ taskId: 'a', passed: false });
    expect('trajectory' in attemptFromRecord({ taskId: 'a', passed: false })).toBe(false);
  });

  it('does not coerce passed, so the gate still rejects the string "false"', () => {
    const attempt = attemptFromRecord({ taskId: 'a', passed: 'false' });
    expect(attempt.passed).toBe('false');
    const arm = Array.from({ length: 2 }, () => attempt);
    expect(codeOf(() => gate({ baseline: arm, candidate: arm }, { k: 1, slaMetric: 'passHatK', tolerance: 0, seed: 1 }))).toBe('malformed');
  });

  it('refuses a record with both a trajectory and messages, or two task ids that disagree', () => {
    expect(codeOf(() => attemptFromRecord({ taskId: 'a', passed: true, trajectory: [], messages: [] }))).toBe('malformed');
    expect(codeOf(() => attemptFromRecord({ taskId: 'a', task_id: 'b', passed: true }))).toBe('malformed');
    expect(attemptFromRecord({ taskId: 'a', task_id: 'a', passed: true }).taskId).toBe('a');
  });

  it('names the record when its transcript is malformed', () => {
    expect(() => attemptFromRecord({ taskId: 'a', passed: true, messages: [7] }, 'base.jsonl line 3')).toThrow(/base\.jsonl line 3: messages\[0\]/);
  });

  it('refuses a record that is not an object', () => {
    expect(codeOf(() => attemptFromRecord(['a', true]))).toBe('malformed');
  });
});

describe('parseAttempts', () => {
  const records = [
    { taskId: 'a', passed: true, trajectory: ['x'] },
    { taskId: 'a', passed: false, trajectory: ['x', 'y'] },
  ];

  it('reads a JSON array and JSONL to the same attempts', () => {
    const fromArray = parseAttempts(JSON.stringify(records, null, 2));
    const fromLines = parseAttempts('﻿' + records.map((r) => JSON.stringify(r)).join('\r\n') + '\n\n');
    expect(fromArray).toEqual(records);
    expect(fromLines).toEqual(records);
  });

  it('reports the line a truncated JSONL file broke on', () => {
    expect(() => parseAttempts('{"taskId":"a","passed":true}\n{"taskId":"a","pas', 'cand.jsonl')).toThrow(/cand\.jsonl line 2 is not valid JSON/);
  });

  it('refuses an empty file and a JSON value that is not a list of records', () => {
    expect(codeOf(() => parseAttempts('  \n'))).toBe('malformed');
    expect(codeOf(() => parseAttempts('{"attempts": []}\n"x"'))).toBe('malformed');
    expect(codeOf(() => parseAttempts('[1, 2]'))).toBe('malformed');
  });
});
