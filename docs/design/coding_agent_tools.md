# Coding agents in Python and Jupyter

An application supplies a prompt and a trusted project directory. NVFLARE
starts the selected coding agent CLI, reports its activity and returns its
public response. The application decides what files to provide, how to
validate the result and whether to act on it.

This separation lets a data discovery notebook collect a draft query and a
training tutorial compare generated programs using the same agent controls.
The CLI owns the model session, tool execution and [skill discovery](skills_architecture.md).
The runner works with or without installed skills.

## Alternatives and decision

**Keep the runner independent of the notebook and offer Jupyter controls first.**
The existing course uses Jupyter notebooks. Its exercises need one deliberate
agent invocation, a project the learner can inspect and a separate decision
to run the local comparison. A Python script needs the same CLI and cleanup
without loading a notebook UI.

| Approach | Where it works well | Trade-off for NVFLARE |
| --- | --- | --- |
| Python runner with Jupyter controls | A notebook author defines an action, such as drafting a query from a schema, and handles the result in Python. | Existing `.ipynb` files can use the controls. NVFLARE maintains CLI adapters, widgets and approval handling. |
| A notebook with built-in agent support, such as marimo | A user and an agent explore live results, revise cells and iterate together. | Moving an existing lesson involves converting it and checking cell dependencies, side effects and permissions. A script still needs a way to invoke the agent. |
| Run the agent in a separate terminal | A developer wants the CLI's native interaction, permissions and tools. | The learner switches contexts and must bring the answer or generated files back into the notebook for comparison. |

### When to consider marimo

For a new data discovery notebook, the user might ask why two sites have
different row counts, inspect a dataframe together with the agent and revise
a plot. [marimo's in-editor assistant](https://docs.marimo.io/guides/editor_features/ai_completion/)
offers read-only access, suggested edits or full access to edit and run cells.
[marimo pair](https://docs.marimo.io/guides/generate_with_ai/marimo_pair/)
connects a coding agent to a running notebook so it can inspect variables,
try code in a scratchpad and modify cells. That live context is valuable for
exploration. It also changes which data and runtime state the agent can see.

For a query draft, the application can instead provide an approved schema
and collect the answer for review. The current runner passes the prompt and
working directory without exposing a notebook inspection interface.
Host filesystem and process permissions still apply.

The [marimo execution model](https://docs.marimo.io/guides/coming_from/jupyter/)
tracks dependencies and reruns dependent cells by default. For example, the
five training and statistics exercises each define `prompt` in a separate
Jupyter cell. A port would need distinct or cell-local names for these inputs.

If a marimo application needs an explicit action with a Python return value,
it could call `run_coding_agent` behind `mo.ui.run_button()` and `mo.stop()`.
Before adopting that approach, verify that editing inputs never repeats a
paid call, cancellation cleans up the CLI and local comparisons require a
separate click. This design review used marimo's documentation. We have
not tested a marimo integration.

## Choosing an entry point

| Caller | Entry point | When work starts | How the caller gets results |
| --- | --- | --- | --- |
| Python script | [`run_coding_agent`](../../nvflare/tool/agent/coding_agent_runner.py) | Immediately | Returns the last public answer as a string. An optional `on_event` receives activity. |
| Notebook with a prepared project | [`agent_panel`](../../nvflare/tool/notebook/agent_prompt_panel.py) | On a button click | Displays the answer and calls the optional `on_result` with successful, nonempty text. |
| Notebook that prepares a project per click | [`show_agent_buttons` and `run_with_activity`](../../nvflare/tool/notebook/agent_prompt_panel.py) | The button calls the application's handler with the selected harness | The handler chooses the directory, runs the agent and can inspect files as well as the returned text. |

### Data discovery with a prepared project

Suppose `./discovery` contains an approved `schema.sql` and any project
skills the agent should use. The notebook can collect candidate queries
without giving the agent a database connection.

```python
from nvflare.tool.notebook import agent_panel

drafts = []
prompt = "Use schema.sql to draft a SELECT query counting samples by site. Return the SQL without running it."
agent_panel(prompt, project_dir="./discovery", on_result=drafts.append)
```

Running the cell captures the prompt and project. Rerun it after editing
the prompt. Each click can incur charges. Review a new draft before using
it. Keep live credentials and records out of the agent's reach and enforce
read-only access at the database if a separate application runs the query.
A prompt alone cannot enforce that policy.

### Training conversion with a fresh project

The [Agent Skills lesson](https://github.com/NVIDIA/NVFlare/pull/5969)
needs a separate project for each attempt. This excerpt shows how the
lesson passes the learner's prompt through unchanged.

```python
def convert_pytorch(prompt, *, harnesses=None):
    _show_controls("pytorch", prompt, harnesses)
```

The lesson's `_show_controls` registers a callback with `show_agent_buttons`.
When the learner clicks, `run_exercise` prepares a project for that harness,
copies the training code and skills, and resolves credentials. It then
hands control to `nvflare.tool.notebook.agent_prompt_panel`.

```python
run_with_activity(
    prompt,
    harness=harness,
    project_dir=project,
    simulator_workspace=project / "workspace",
    credentials=credentials,
)
```

The exercise name selects the inputs and reference job. The agent uses the
prompt and project files to select a skill and write `client.py` and `job.py`.

The same pattern serves Lightning, Hugging Face and the two statistics
exercises. The lesson owns the editable prompts, reference implementations
and result checks. A separate **Run and compare** click executes both jobs
on the Jupyter host after code review. Agent success alone cannot establish
that either job ran correctly. Other notebooks can reuse the controls
without importing any course code.

## How a notebook run works

```mermaid
sequenceDiagram
    actor User
    participant App as Notebook
    participant Panel as Agent panel
    participant Runner as Python runner
    participant CLI as Agent CLI
    App->>Panel: Register prompt and handler
    Panel-->>User: Display agent buttons
    User->>Panel: Select an agent
    Panel->>Panel: Disable this set of buttons
    Panel->>App: Invoke handler with selected harness
    App->>Panel: run_with_activity in the chosen project
    Panel->>Runner: Prompt, project and harness
    Runner->>CLI: Start process and send prompt on stdin
    CLI-->>Runner: Events and response
    Runner-->>Panel: Public activity and final text
    Panel-->>App: Return text to handler
    App-->>User: Present results for review
```

The standard `agent_panel` supplies the handler for a prepared project.
By default, it shows buttons for enabled CLIs found on the kernel's path.
Displaying the buttons does not sign in, start an agent or check model access.
The panel detaches click handlers before starting work so a queued click
cannot start a second paid call. It restores the buttons when the handler
finishes. If `on_result` fails, the panel reports the callback failure and
leaves the answer visible. It never retries the agent on the callback's behalf.

## Adapting a CLI

An [`AgentHarness`](../../nvflare/tool/agent/coding_agent_harness.py)
describes how to invoke a CLI. For a CLI that reads a prompt on standard
input, supply a name, a command tuple and a `parse_line` function. Pass
the instance directly to `run_coding_agent(..., harness=adapter)` or
`agent_panel(..., harnesses=[adapter])`. This keeps a project's custom
adapters independent of the built-in discovery list.

- **Command and project.** The runner resolves the executable and working
  directory before launch. An optional `project_root` restricts the launch
  directory. `skills_dir` tells an application where to stage skills.
  The CLI configuration or command arguments select the model.
- **Public events.** A parser yields `(label, detail)` pairs and omits private
  tool output. `Agent` supplies a complete response. A later complete response
  can replace `Incomplete` after a retry. `Error` remains terminal. A nonzero
  exit, unresolved incomplete answer or timeout prevents delivery to
  `on_result`. For a CLI with a private `--export` file, `parse_export`
  selects public events after a successful exit.
- **Credentials.** A trusted `credential_provider(name)` returns environment
  overrides for one invocation. An empty mapping leaves login to the CLI.
  Replace the provider independently of the parser, for example to use a
  [secret manager](../../nvflare/tool/notebook/README.md#change-how-an-agent-signs-in).
  The [authentication helpers](../../nvflare/tool/agent/coding_agent_auth.py)
  filter inherited variables and mask known credential values. The runner
  passes the selected credentials in the CLI environment. Child processes
  can inherit them. Redaction cannot protect arbitrary secrets in files.

### Interactive permissions

An interactive protocol needs a way to reply while the CLI is still running.
The built-in Devin notebook integration uses a background worker so Jupyter
can receive approval clicks. The [Devin adapter](../../nvflare/tool/agent/devin_acp.py)
checks existing workspace trust and exchanges Agent Client Protocol messages
over stdin and stdout. Plain Python uses the noninteractive CLI path.

For each `session/request_permission`, the adapter matches the tool call ID
to the announced shell command and checks its identity and arguments. The
[approval widget](../../nvflare/tool/notebook/agent_activity.py) displays the
full command for manual review. **Allow all for this run** tells the widget
to approve the current command and subsequent valid shell requests automatically.
The adapter checks each request and replies with a single-use `allow_once`.
A changed command during review stops the run. **Ask each time** clears the
choice, and the panel disposes of it when the run ends. Devin's workspace
trust and permission mode stay unchanged by that choice.

## Execution boundaries

Use a trusted project and kernel. Agents can share context with their provider,
edit files and execute commands with their configured permissions. A working
directory and a filtered environment do not isolate a process. The built-in
Pi harness uses a dedicated Docker Sandbox, a shared workspace and restricted
file tools. Running its generated code later on the host is a separate decision.

The runner limits each agent invocation to 15 minutes, including approval time.
On POSIX a [process guard](../../nvflare/tool/agent/_process_guard.py) stops
the CLI's process group on exit, interruption, timeout or loss of the parent
process. Closing a browser tab can leave the kernel running. Detached
processes and work inside Docker can outlive the local CLI. On Windows
the runner can stop only its direct child while the parent is alive.

See the [integration guide](../../nvflare/tool/notebook/README.md) for setup,
agent-specific permissions and examples. The [runner integration tests](../../tests/integration_test/fast/coding_agent_runner_test.py)
exercise process cleanup, permission exchanges and the Pi file guard with
local fixtures.
