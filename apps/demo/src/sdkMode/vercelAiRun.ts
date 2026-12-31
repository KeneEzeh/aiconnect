// The Vercel AI SDK, unchanged but for its provider options: `streamText` runs the tool loop.

import type { ChatTurn } from '@tensorpass/aiconnect-react';
import { createOpenAI } from '@ai-sdk/openai';
import { jsonSchema, stepCountIs, streamText, tool } from 'ai';
import type { ModelMessage } from 'ai';
import type { ReplayStep } from './sdkHistory.ts';
import { replaySteps } from './sdkHistory.ts';
import { catalogTools, MAX_STEPS, runTool } from './sdkRun.ts';
import type { SdkRunner } from './sdkRun.ts';

function vercelStep(step: ReplayStep): ModelMessage[] {
  if (!step.calls.length) {
    return [{ role: 'assistant', content: step.text }];
  }
  const assistant: ModelMessage = {
    role: 'assistant',
    content: [
      ...(step.text ? [{ type: 'text' as const, text: step.text }] : []),
      ...step.calls.map(({ call }) => ({
        type: 'tool-call' as const, toolCallId: call.id, toolName: call.name, input: call.arguments,
      })),
    ],
  };
  const results: ModelMessage = {
    role: 'tool',
    content: step.calls.map(({ call, result }) => ({
      type: 'tool-result', toolCallId: call.id, toolName: call.name, output: { type: 'text', value: result },
    })),
  };
  return [assistant, results];
}

function vercelTurn(turn: ChatTurn): ModelMessage[] {
  return [{ role: 'user', content: turn.question }, ...replaySteps(turn).flatMap(vercelStep)];
}

// A first question stays a prompt. Once a turn has completed, the request is that history plus the
// new question, and the system prompt stays the `system` option.
export function vercelMessages(history: readonly ChatTurn[], question: string):
  { prompt: string } | { messages: ModelMessage[] } {
  const messages = history.flatMap(vercelTurn);
  return messages.length ? { messages: [...messages, { role: 'user', content: question }] } : { prompt: question };
}

export const runVercelAi: SdkRunner = async (run) => {
  const openai = createOpenAI({ apiKey: run.aiconnect.sdkOptions.apiKey, fetch: run.aiconnect.fetch });
  const tools = Object.fromEntries((await catalogTools()).map((definition) => [definition.name, tool({
    description: definition.description,
    inputSchema: jsonSchema<Record<string, unknown>>(definition.inputSchema),
    execute: (args, { toolCallId }) => runTool(run, { id: toolCallId, name: definition.name, arguments: args }),
  })]));
  const result = streamText({
    model: openai('gpt-6-luna'),
    system: run.system,
    ...vercelMessages(run.history, run.question),
    tools,
    stopWhen: stepCountIs(MAX_STEPS),
    abortSignal: run.signal,
  });
  for await (const part of result.fullStream) {
    if (part.type === 'text-delta') {
      run.onText(part.text);
    } else if (part.type === 'error') {
      throw part.error;
    }
  }
};
