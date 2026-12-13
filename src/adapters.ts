import { GateError, type Attempt } from './types.js';

/**
 * Adapters from the shapes a harness already has to the `Attempt` the gate
 * takes.
 *
 * Nobody logs `trajectory: string[]`. What is on disk is the transcript: an
 * Anthropic Messages array with `tool_use` blocks, an OpenAI chat array with
 * `tool_calls`, a Responses API item list with `function_call` items. Asking
 * every caller to write that reduction themselves is asking for five slightly
 * different reductions, and a trajectory delta between two of them measures
 * the adapters rather than the agent.
 */

type Json = Record<string, unknown>;

const isObject = (value: unknown): value is Json =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

function describe(value: unknown): string {
  if (value === null) return 'null';
  if (Array.isArray(value)) return 'an array';
  return typeof value === 'string' ? JSON.stringify(value) : typeof value;
}

function toolName(value: unknown, where: string): string {
  if (typeof value !== 'string' || value.length === 0) {
    throw new GateError(
      `${where} is a tool call with no name (got ${describe(value)}). A trajectory is a sequence of ` +
        `step labels, and skipping the call would shorten it while labelling it "undefined" would ` +
        `make every unnamed call look like the same tool. Fix the transcript, or build the ` +
        `trajectory yourself and pass it as \`trajectory\`.`,
      'malformed',
    );
  }
  return value;
}

/** Responses API built-in tools arrive as `web_search_call`, `file_search_call` and so on, with no name field. */
const BUILT_IN_CALL = /^([a-z_]+)_call$/;

/**
 * Reduce a transcript to the ordered tool names the model called.
 *
 * Reads, in the order they appear:
 * - Anthropic Messages API: `tool_use`, `server_tool_use` and `mcp_tool_use`
 *   content blocks on assistant messages.
 * - OpenAI Chat Completions: `tool_calls[].function.name` on assistant
 *   messages, and the legacy single `function_call`.
 * - OpenAI Responses API: top-level `function_call` items by name, and the
 *   built-in `*_call` items by type (`web_search_call` becomes `web_search`).
 * - Vercel AI SDK: `tool-call` content parts by `toolName`.
 *
 * Everything else is skipped: text, thinking, tool results, user and system
 * turns. Only what the model chose to do is a step. A transcript with no tool
 * calls returns `[]`, which the gate reads as "recorded, and the agent took no
 * steps", not as "nothing recorded".
 */
export function trajectoryFromMessages(messages: readonly unknown[]): string[] {
  if (!Array.isArray(messages)) {
    throw new GateError(
      `trajectoryFromMessages takes the array of messages, but got ${describe(messages)}. Pass the ` +
        `\`messages\` array you sent to the API plus the final assistant turn, or the Responses API ` +
        `\`output\` item list.`,
      'malformed',
    );
  }
  const steps: string[] = [];
  messages.forEach((message: unknown, index: number) => {
    if (!isObject(message)) {
      throw new GateError(
        `messages[${index}] is ${describe(message)}, not a message object. A hole in the transcript ` +
          `cannot be told apart from a turn with no tool calls, so it is rejected rather than skipped.`,
        'malformed',
      );
    }
    const at = `messages[${index}]`;
    const type = message['type'];
    if (type === 'function_call' || type === 'mcp_call' || type === 'custom_tool_call') {
      steps.push(toolName(message['name'], at));
      return;
    }
    if (typeof type === 'string' && message['role'] === undefined) {
      const builtIn = BUILT_IN_CALL.exec(type);
      if (builtIn) steps.push(builtIn[1] as string);
      return;
    }
    if (message['role'] !== 'assistant') return;

    const content = message['content'];
    if (Array.isArray(content)) {
      content.forEach((block: unknown, blockIndex: number) => {
        if (!isObject(block)) return;
        const where = `${at}.content[${blockIndex}]`;
        const blockType = block['type'];
        if (blockType === 'tool_use' || blockType === 'server_tool_use' || blockType === 'mcp_tool_use') {
          steps.push(toolName(block['name'], where));
        } else if (blockType === 'tool-call') {
          steps.push(toolName(block['toolName'], where));
        }
      });
    }

    const toolCalls = message['tool_calls'];
    if (Array.isArray(toolCalls)) {
      toolCalls.forEach((call: unknown, callIndex: number) => {
        const where = `${at}.tool_calls[${callIndex}]`;
        if (!isObject(call)) {
          throw new GateError(`${where} is ${describe(call)}, not a tool call object.`, 'malformed');
        }
        const fn = call['function'] ?? call['custom'];
        steps.push(toolName(isObject(fn) ? fn['name'] : call['name'], where));
      });
    } else if (isObject(message['function_call'])) {
      steps.push(toolName(message['function_call']['name'], `${at}.function_call`));
    }
  });
  return steps;
}

/**
 * Turn one logged record into an `Attempt`.
 *
 * Accepts `taskId` or `task_id`, and either a ready `trajectory` or a
 * `messages` transcript that is reduced with {@link trajectoryFromMessages}.
 * `passed` is carried through untouched: the gate rejects anything that is
 * not a boolean, and coercing here would hide exactly the `"false"` string it
 * exists to catch.
 */
export function attemptFromRecord(record: unknown, where = 'record'): Attempt {
  if (!isObject(record)) {
    throw new GateError(
      `${where} is ${describe(record)}, not an object. Each attempt is one object with a taskId, a ` +
        `boolean passed, and optionally a trajectory or a messages transcript.`,
      'malformed',
    );
  }
  if (record['taskId'] !== undefined && record['task_id'] !== undefined && record['taskId'] !== record['task_id']) {
    throw new GateError(
      `${where} has both taskId (${describe(record['taskId'])}) and task_id (${describe(record['task_id'])}) ` +
        `and they disagree. The task is the unit everything is paired and resampled on, so which one ` +
        `wins is not a detail. Keep one.`,
      'malformed',
    );
  }
  if (record['trajectory'] !== undefined && record['messages'] !== undefined) {
    throw new GateError(
      `${where} has both a trajectory and a messages transcript. If they agree one is redundant, and ` +
        `if they disagree the trajectory report depends on which is read. Keep one.`,
      'malformed',
    );
  }
  const attempt = {
    taskId: record['taskId'] ?? record['task_id'],
    passed: record['passed'],
  } as Attempt;
  if (record['messages'] !== undefined) {
    try {
      attempt.trajectory = trajectoryFromMessages(record['messages'] as unknown[]);
    } catch (error) {
      if (error instanceof GateError) throw new GateError(`${where}: ${error.message}`, error.code);
      throw error;
    }
  } else if (record['trajectory'] !== undefined) {
    attempt.trajectory = record['trajectory'] as string[];
  }
  return attempt;
}

function parseJson(text: string, where: string): unknown {
  try {
    return JSON.parse(text);
  } catch (error) {
    throw new GateError(
      `${where} is not valid JSON (${(error as Error).message}). A truncated log usually means the ` +
        `harness died mid-write, and gating on the attempts that happened to be flushed compares a ` +
        `suite to a prefix of itself. Re-export the run.`,
      'malformed',
    );
  }
}

/**
 * Parse one arm from text: a JSON array of records, or JSONL with one record
 * per line. Blank lines are ignored; anything else that fails to parse
 * throws with the line number.
 */
export function parseAttempts(text: string, source = 'input'): Attempt[] {
  const trimmed = text.replace(/^﻿/, '').trim();
  if (trimmed.length === 0) {
    throw new GateError(
      `${source} is empty. An arm with no attempts cannot be compared to anything; check that the ` +
        `harness wrote its results where the gate is reading them.`,
      'malformed',
    );
  }
  if (trimmed.startsWith('[')) {
    const parsed = parseJson(trimmed, source);
    if (!Array.isArray(parsed)) {
      throw new GateError(`${source} must be a JSON array of attempt records.`, 'malformed');
    }
    return parsed.map((record: unknown, i: number) => attemptFromRecord(record, `${source}[${i}]`));
  }
  const attempts: Attempt[] = [];
  trimmed.split(/\r?\n/).forEach((line, i) => {
    if (line.trim().length === 0) return;
    const where = `${source} line ${i + 1}`;
    attempts.push(attemptFromRecord(parseJson(line, where), where));
  });
  return attempts;
}
