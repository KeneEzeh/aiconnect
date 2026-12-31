// Completed turns as the steps a runner replays: the text the model wrote before a tool call, the calls
// it made together, and the text it wrote after the last result. One unfinished call drops the whole
// request it belonged to, since a provider cannot be sent part of that request.

import type { ToolCall } from '@tensorpass/aiconnect';
import type { ChatTurn } from '@tensorpass/aiconnect-react';

export interface ReplayCall {
  call: ToolCall;
  result: string;
}

// `text` is the answer written since the previous step. `calls` that share an `answerBefore` were
// asked together, so a runner sends them on one assistant message and then their results.
export interface ReplayStep {
  text: string;
  calls: ReplayCall[];
}

// Calls the model asked for together. Undefined when one of them never finished: replaying the
// finished ones alone would look like a different request.
function callsOf(group: ChatTurn['tools']): ReplayCall[] | undefined {
  const calls: ReplayCall[] = [];
  for (const activity of group) {
    if (activity.result === null) {
      return undefined;
    }
    calls.push({ call: activity.call, result: activity.result });
  }
  return calls;
}

// The steps of one completed turn. Calls that share a recorded `answerBefore` are one request.
// Calls with no recorded place are separate requests: nothing shows they were asked together. If
// any call in a request has no result, that request and everything after it are left out. Earlier
// requests that finished stay, and so does the text written before the unfinished request.
export function replaySteps(turn: ChatTurn): ReplayStep[] {
  const steps: ReplayStep[] = [];
  let boundary = 0;
  let index = 0;
  while (index < turn.tools.length) {
    const at = turn.tools[index].answerBefore;
    let next = index + 1;
    while (at !== undefined && next < turn.tools.length && turn.tools[next].answerBefore === at) {
      next += 1;
    }
    const calls = callsOf(turn.tools.slice(index, next));
    if (!calls) {
      const cut = at ?? boundary;
      return [...steps, ...textOnly(turn.answer.slice(boundary, cut))];
    }
    if (at === undefined) {
      steps.push({ text: '', calls });
    } else {
      steps.push({ text: turn.answer.slice(boundary, at), calls });
      boundary = at;
    }
    index = next;
  }
  return [...steps, ...textOnly(turn.answer.slice(boundary))];
}

function textOnly(text: string): ReplayStep[] {
  return text ? [{ text, calls: [] }] : [];
}
