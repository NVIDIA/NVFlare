# Coding agents in Python and Jupyter

An application supplies a prompt and a trusted project directory. NVFLARE
starts the selected coding agent CLI, reports its activity and returns its
public response. The application decides what files to provide, how to
validate the result and whether to act on it.

This separation lets a data discovery notebook collect a draft query and a
training tutorial compare generated programs using the same agent controls.
The CLI owns the model session, tool execution and [skill discovery](skills_architecture.md).
The runner works with or without installed skills.

## Design decision

**Keep Jupyter as the standard for existing and new NVFLARE notebooks.**
Use a shared Python runner for agent execution and Jupyter widgets for user
interaction. This preserves the existing `.ipynb` workflow and lets Python
scripts use the runner without loading a notebook UI.

Running a cell displays the controls. The user decides when to start a
potentially paid agent session. Each application decides what to do with
the result. For example, a data discovery notebook can collect a draft query
for review, while the training tutorial offers a separate button to compare
the generated job with a reference implementation.

## Alternative design choices

| Alternative | Why not chosen |
| --- | --- |
| Move the course to marimo | The exercises need an explicit run button and reviewable results. Jupyter already supports both. Migrating would require converting the notebooks and rechecking when each cell can trigger a paid call. |
| Use marimo for new notebooks while keeping Jupyter for the course | Supporting two environments would duplicate setup instructions and testing for sign-in, approvals, cancellation and result handling. Data discovery can use the existing Jupyter controls to collect a draft for review. |
| Require a separate terminal for every run | Learners would have to switch contexts and bring generated files or responses back into the notebook for comparison. |
| Keep the runner inside the tutorial | Other notebooks and Python scripts would depend on course code for process management and credentials. |
| Hard-code each CLI and sign-in flow in the widget | Adding a CLI or changing a credential source would require editing the shared UI. A harness and a credential callback let applications supply those choices independently. |
| Let the kernel manage only the direct CLI process | A child can keep the output stream open after the CLI exits. A kernel restart can also leave workers running. The POSIX guard can clean up the process group in both cases. |
| Run Pi directly on the host | A host process would inherit the user's filesystem access. The Docker Sandbox limits shared host files to a dedicated workspace. |

### What a move to marimo would change

The [design analysis of Jupyter and marimo](jupyter_marimo_design_analysis.md)
explains why NVFLARE keeps Jupyter and which parts of agent communication
could use the Agent Client Protocol (ACP) independently of the notebook.

[marimo's in-editor assistant](https://docs.marimo.io/guides/editor_features/ai_completion/)
can suggest edits or run cells with the user's permission.
[marimo pair](https://docs.marimo.io/guides/generate_with_ai/marimo_pair/)
lets a coding agent inspect live variables, try code in a scratchpad and
modify cells. These capabilities help with interactive exploration. For
the current workflows, the application can provide an approved schema or
training files in the project directory. The agent can draft the query or
convert the files without inspecting live notebook variables.

The [marimo execution model](https://docs.marimo.io/guides/coming_from/jupyter/)
also changes how cells share state. The five course exercises each define
`prompt` in a separate Jupyter cell. A port would need distinct or cell-local
names. marimo supports explicit run buttons, but dependent cells rerun by
default. We would need to verify that editing a prompt never repeats a paid
call or starts a local comparison. This assessment uses marimo's published
documentation. We have not tested a marimo integration.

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
checks existing workspace trust and exchanges Agent Client Protocol (ACP) messages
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
