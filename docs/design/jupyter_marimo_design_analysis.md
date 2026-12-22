# Design analysis — why NVFLARE keeps Jupyter after evaluating marimo

**Decision.** NVFLARE will keep [Jupyter and the Python runner](coding_agent_tools.md)
for existing and new notebooks. We evaluated marimo as an alternative by
reviewing its source and documentation. No marimo integration is planned.

**marimo deprecated its experimental external-agent panel in favor of Pair.**
On November 4, 2026, marimo merged [PR #11634][deprecation-pr], removed
the External Agents toggle from Labs and marked [`external_agents`][deprecated]
deprecated in its configuration schema. The [panel source][panel] remains
in the revision reviewed here. The panel used the [Agent Client Protocol
(ACP)][acp]. The deprecation applies to the editor feature. ACP remains
independently maintained and NVFLARE uses it for interactive Devin approvals.

| Integration | Who starts the work | What can be reused |
| --- | --- | --- |
| NVFLARE runner | A Python caller or a learner in Jupyter starts one CLI invocation in a project directory. | Applications share process management, credential filtering, activity reporting and result callbacks. |
| marimo Pair | A coding agent starts or joins a notebook and operates on its live kernel. | Different agents can use the same skill and notebook tools. Delivering messages to existing conversations requires additional adapters. |
| Deprecated marimo ACP panel | The user starts a conversation in the editor with a connected agent. | The protocol standardizes session messages and permission requests. The panel itself depends on marimo's frontend. |

## What the course needs

In the [PyTorch exercise][lesson], learners convert a single-site image
classifier into a two-site FedAvg job. They then change the prompt from
three rounds to one and compare the results. Keeping the two attempts
separate matters because both the generated code and the measurements
can change.

| Learner action | What the notebook must preserve |
| --- | --- |
| Edit the prompt or run all cells | Display the controls without starting a paid invocation. |
| Start a conversion | Send the visible prompt and copy the starter files and skills into a fresh project. Keep the hand-written solution outside that project. |
| Review the agent's work | Show progress, handle any Devin approval request and display the generated `client.py` and `job.py` alongside the reference files. |
| Run the comparison | Execute both jobs locally in separate workspaces. Compare each site's round accuracy and the final global model. A retry must work without another agent call. |

An agent with shell access can run its generated job during conversion.
The lesson treats those results as unverified. The distinction mattered in
the [image statistics failure](https://github.com/NVIDIA/NVFlare/pull/6095).
The agent produced both files, but all four clients failed to initialize.
After correcting the generator argument, we reran the comparison without
calling an agent. All 20 histogram bins matched at every site.

## Which tradeoffs determine the notebook choice?

**Existing course.** The [self-paced course][course] already contained
105 Jupyter notebooks at the revision evaluated. Jupyter supports the
workflow above using the existing kernel and widgets. Moving one lesson
would introduce a second environment for learners. Moving the course
would require converting notebooks and checking their execution order.

**Reactive execution.** marimo can keep dependent outputs current when
an input changes. It also supports [explicit run buttons][button]. A port
could retain the Python runner and put the agent call and comparison
behind separate buttons. Under [marimo's execution model][reactivity],
the five exercises that each define `prompt` would need distinct or
cell-local names. We would also need to test that changing the round count
keeps the previous result available without triggering another paid call.

**New notebooks.** Keeping one environment lets authors reuse the tested
sign-in, progress, approval and retry controls. A second frontend would
need its own tests for these interactions. Revisit that cost if a workflow
requires the agent to explore live kernel state or edit dependent cells
alongside the user. The conversion lesson supplies its inputs as files.
The runner exposes no kernel API, though a local CLI still has the access
its operating system permissions allow.

## How marimo supports different agents

**Pair connects an agent to a live notebook.** The [Pair skill][skill] teaches an
agent to find a notebook with `marimo pair list` and work in its kernel
with `marimo pair execute` or the Model Context Protocol (MCP). The
[Pair dialog][dialog] builds launch commands for Claude Code, Codex and
OpenCode and provides a prompt for other agents. The [installation options][install]
include the Agent Skills installer, a Claude Code plugin and an OpenCode
catalog. The skill lets the agent inspect variables, edit cells and execute
Python in the shared kernel.

Sending a message from the notebook back to an existing conversation
requires additional integration. Pair's [inbox adapters][inboxes] detect
Codex, Claude Code, OpenCode and Antigravity conversations. The registry
reviewed here has no Devin or Pi inbox adapter. An agent can use the Pair
CLI without supporting inbox delivery.

**The deprecated panel used a common ACP client.** Its [React client][panel]
connects through a WebSocket bridge to a process that speaks ACP over
standard input and output. The [launch configuration][commands] shows
how one UI could manage sessions, tool updates, approvals and cancellation
across five agents.

| Agent | Command in the deprecated panel |
| --- | --- |
| Claude Code | `npx @agentclientprotocol/claude-agent-acp` |
| Codex | `npx @zed-industries/codex-acp` |
| Gemini CLI | `npx @google/gemini-cli --experimental-acp` |
| OpenCode | `npx opencode-ai acp` |
| Cursor | `agent acp` |

This panel had the most overlap with the NVFLARE controls. Reusing it
would couple us to a deprecated editor feature and still leave Python
scripts without a runner. marimo's [built-in editor assistant][editor]
is a separate feature.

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

[deprecation-pr]: https://github.com/marimo-team/marimo/pull/11634
[lesson]: https://github.com/chesterxgchen/NVFlare/blob/41818c827e79ac0fb31a837de23ca6b648667213/examples/tutorials/self-paced-training/part-1_federated_learning_introduction/chapter-2_develop_federated_learning_applications/02.5_agent_skills/agent_skills.ipynb
[course]: https://github.com/NVIDIA/NVFlare/tree/017a5081d449100775391f2c9a20e73bf7e443a0/examples/tutorials/self-paced-training
[button]: https://github.com/marimo-team/marimo/blob/36ce09b0b401e51268bc31883509af1abf33705d/docs/examples/running_cells/run_button.md
[reactivity]: https://github.com/marimo-team/marimo/blob/36ce09b0b401e51268bc31883509af1abf33705d/docs/guides/coming_from/jupyter.md
[editor]: https://docs.marimo.io/guides/editor_features/ai_completion/
[install]: https://github.com/marimo-team/marimo-pair/blob/ae53fe4a7c781502f83f7a02076cd27c45e1c48b/README.md
[skill]: https://github.com/marimo-team/marimo-pair/blob/ae53fe4a7c781502f83f7a02076cd27c45e1c48b/skills/marimo-pair/SKILL.md
[dialog]: https://github.com/marimo-team/marimo/blob/36ce09b0b401e51268bc31883509af1abf33705d/frontend/src/components/editor/actions/pair-with-agent-commands.ts
[inboxes]: https://github.com/marimo-team/marimo/blob/36ce09b0b401e51268bc31883509af1abf33705d/marimo/_cli/pair/harnesses/__init__.py
[panel]: https://github.com/marimo-team/marimo/blob/36ce09b0b401e51268bc31883509af1abf33705d/frontend/src/components/chat/acp/agent-panel.tsx
[commands]: https://github.com/marimo-team/marimo/blob/36ce09b0b401e51268bc31883509af1abf33705d/frontend/src/components/chat/acp/state.ts
[deprecated]: https://github.com/marimo-team/marimo/blob/36ce09b0b401e51268bc31883509af1abf33705d/marimo/_config/config_schema.py#L959-L966
[acp]: https://github.com/agentclientprotocol/agent-client-protocol
[sdk]: https://github.com/agentclientprotocol/python-sdk
