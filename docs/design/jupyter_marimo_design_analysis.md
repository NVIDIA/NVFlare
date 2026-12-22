# Design analysis — why NVFLARE keeps Jupyter after evaluating marimo

**Decision.** NVFLARE will keep [Jupyter and the Python runner](coding_agent_tools.md)
for existing and new notebooks. We evaluated marimo as an alternative by
reviewing its source and documentation. No marimo integration is planned.

The main overlap with marimo is handling agent sessions, progress and
permission requests. The choice of protocol is independent of the notebook.
NVFLARE already uses the [Agent Client Protocol (ACP)][acp] for interactive
Devin sessions in Jupyter.

## Who controls the work?

Suppose a researcher wants a SQL query that counts samples by site.

| Integration | How the user starts | What happens next |
| --- | --- | --- |
| NVFLARE in Jupyter | Ask for a query using the project's approved `schema.sql` and click an agent button. | The runner starts a CLI for one task. The application receives the draft SQL for review and decides whether to run it. |
| marimo Pair | Connect a coding agent to a running notebook. | The agent can inspect a live data frame, edit a cell and run Python in the shared kernel. |
| marimo's experimental ACP panel | Start a conversation with an external agent in the editor. | The panel sends prompts, displays tool activity and handles permission requests over ACP. |

Pair is useful when the task depends on live notebook state. Drafting SQL
from a schema or converting a training script only requires project files.
The NVFLARE runner exposes no kernel API to the agent. A local CLI can
still access resources allowed by its operating system permissions. Keep
database credentials and sensitive records out of its reach.

## How marimo supports different agents

**Pair shares a skill across agents.** The [Pair skill][skill] teaches an
agent to find a notebook with `marimo pair list` and work in its kernel
with `marimo pair execute` or the Model Context Protocol (MCP). The
[Pair dialog][dialog] builds launch commands for Claude Code, Codex and
OpenCode and provides a prompt for other agents.

Sending a message from the notebook back to an existing conversation
requires additional integration. Pair's [inbox adapters][inboxes] detect
Codex, Claude Code, OpenCode and Antigravity conversations. An agent can
use the Pair CLI without supporting inbox delivery.

**The external-agent panel uses a common ACP client.** Its [React client][panel]
connects through a WebSocket bridge to a process that speaks ACP over
standard input and output. The [launch configuration][commands] selects
an ACP adapter for Codex or Claude Code, or an ACP command for Gemini CLI,
OpenCode or Cursor. This panel is the closest match to the NVFLARE
permission UI, but it depends on marimo's editor and cannot serve a
standalone Python caller. marimo [deprecated the panel][deprecated] and
recommends Pair. ACP remains available independently.

## What could we share through ACP?

ACP defines how a client such as a notebook UI communicates with a coding
agent. The client can open a session, send a prompt, receive tool updates,
reply to a permission request and cancel a turn. The agent can follow a
skill to complete the task and use MCP to access tools.

| NVFLARE harness | Current interface | What the integration must preserve |
| --- | --- | --- |
| Codex | `codex exec --json` | Workspace write policy and networking for simulator sockets |
| Claude Code | `claude -p --output-format stream-json` | Opt-in availability and the configured permission mode |
| Devin Local | `devin acp` in Jupyter, print mode with a private export in plain Python | Workspace trust, exact command review and a noninteractive path for scripts |
| Pi | `pi --mode json` in a Docker Sandbox | Restricted file tools, the workspace boundary and detection of incomplete responses after retries |

A common client could replace repeated session setup and message parsing
for ACP agents. It would still need a policy for acting on those messages.
For example, the [Devin adapter](../../nvflare/tool/agent/devin_acp.py)
matches a permission request to the tool call and command shown to the
user. If the action changes while the user is deciding, the adapter stops
the run. A well-formed ACP message alone cannot establish what the user saw.

Of the [NVFLARE harnesses](../../nvflare/tool/agent/coding_agent_harness.py),
only interactive Devin uses ACP. Switching all four would add dependencies
and require revalidating each agent's behavior.
For a second ACP integration, test the [Python SDK][sdk] against both
agents. Verify that a changed command cannot receive a pending approval,
an incomplete answer never reaches the result callback, and interruption
still triggers [process cleanup](coding_agent_tools.md#execution-boundaries).
Keep credential filtering and sandbox setup in the runner and harnesses.

This comparison uses published source and documentation. We have not run
marimo or tested a replacement ACP client.

[skill]: https://github.com/marimo-team/marimo-pair/blob/ae53fe4a7c781502f83f7a02076cd27c45e1c48b/skills/marimo-pair/SKILL.md
[dialog]: https://github.com/marimo-team/marimo/blob/36ce09b0b401e51268bc31883509af1abf33705d/frontend/src/components/editor/actions/pair-with-agent-commands.ts
[inboxes]: https://github.com/marimo-team/marimo/blob/36ce09b0b401e51268bc31883509af1abf33705d/marimo/_cli/pair/harnesses/__init__.py
[panel]: https://github.com/marimo-team/marimo/blob/36ce09b0b401e51268bc31883509af1abf33705d/frontend/src/components/chat/acp/agent-panel.tsx
[commands]: https://github.com/marimo-team/marimo/blob/36ce09b0b401e51268bc31883509af1abf33705d/frontend/src/components/chat/acp/state.ts
[deprecated]: https://github.com/marimo-team/marimo/blob/36ce09b0b401e51268bc31883509af1abf33705d/marimo/_config/config_schema.py#L959-L966
[acp]: https://github.com/agentclientprotocol/agent-client-protocol
[sdk]: https://github.com/agentclientprotocol/python-sdk
