# Use coding agents from a notebook

See the [Python and Jupyter design](../../../docs/design/coding_agent_tools.md) for how applications share the runner, supply a harness and handle results.

Install `ipywidgets` in the Jupyter kernel. Sign in to one enabled CLI and use a trusted project with approved inputs. Each click starts a new CLI session and may incur charges. Agents can send context to a provider, edit files and run commands.

## Enable agents

The default list is `codex,devin,pi`. The panel shows enabled commands found on the kernel's absolute search path. Pi also requires an explicit Docker Sandbox and workspace. Claude Code is opt-in. Use only agents and models allowed by your organization and region.

To enable agents in a notebook, uncomment the settings you need in a Python cell.

```python
import os
from pathlib import Path

# Include Claude Code where permitted.
# os.environ["NVFLARE_NOTEBOOK_AGENTS"] = "codex,devin,pi,claude"

# Use the name and shared folder of a prepared Pi sandbox.
# os.environ["NVFLARE_PI_SANDBOX"] = "nvflare-pi"
# os.environ["NVFLARE_PI_WORKSPACE"] = str(Path.home() / "nvflare-pi")
```

To set the agent list for a Jupyter server, run this in the terminal that starts Jupyter.

```bash
export NVFLARE_NOTEBOOK_AGENTS=codex,claude,devin,pi
```

| Agent | Model | Execution and sign-in |
| --- | --- | --- |
| Codex | Configured CLI model | `codex login`. Uses `workspace-write` with networking enabled for simulator sockets. Outbound connections are possible. |
| Claude Code | Configured CLI model | `claude auth login`. Uses `auto` permissions. |
| Devin Local | Kimi K3 Low | On POSIX hosts, use `devin auth login`. Workspace trust applies in both the default `accept-edits` mode and optional Smart mode. |
| Pi | Kimi K3 Low | Use a dedicated Docker Sandbox on a POSIX host. Reuse its login or sign in from a notebook cell. |

Run `available_harnesses()` from `nvflare.tool.notebook` to see the choices. Detection starts no CLI and cannot check sign-in, model access or sandbox readiness. Set the variable to an empty string to hide all default buttons. A notebook author can supply explicit `harnesses` instead. Button visibility is a UI preference. Enforce access policies on the host and provider.

Before using Devin, run `devin` in your project directory and review its workspace trust request. Devin can read outside the project. The built-in Devin buttons use the local Agent Client Protocol (`devin acp`, tested with Devin CLI 3000.17.27). The notebook checks that the resolved project or an ancestor is listed in Devin's `trusted_workspaces.json` under `$XDG_DATA_HOME/devin/cli` (default `~/.local/share/devin/cli`). It stops before launch if it cannot verify that grant. It never changes the trust list. The CLI may keep its own session records.

Devin can edit project files by default. Its existing permissions may allow some commands without asking. When Devin requests approval, review the full shell command below the live activity log and check any scripts it invokes. Choose **Allow once** for that command or **Deny** to let Devin continue without it. The notebook rejects permission requests that conflict with the announced tool or command. If Devin changes the action during review, the notebook stops the run without sending approval.

**Allow all for this run** approves the current shell command and automatically approves subsequent shell requests during this run. These commands can read data, change files and use the network with your permissions on the Jupyter host. Use this option only if you trust the project and are comfortable running unseen commands. **Ask each time** restores review for future requests. Each new run starts with manual review. The notebook never grants permanent permission and always declines unsupported requests, including those without a complete, displayable shell command. Keep the notebook private and use only a trusted kernel. Anyone with control of the same session can operate its widgets.

If your organization permits [Devin Smart mode](https://docs.devin.ai/cli/reference/permissions#smart-mode), check **Use Devin Smart for one run** before clicking Devin. This lets a separate model approve actions such as shell commands and web requests on the Jupyter host. Smart mode provides no sandbox. It can still require confirmation. The checkbox resets after a click and leaves your CLI settings unchanged.

Each agent run has a 15-minute limit, including approval time. Use **Stop Devin** for Devin, which runs in the background so the notebook can receive clicks. Use **Kernel → Interrupt Kernel** for the other agents. On POSIX hosts, the runner stops the local process group on completion, timeout or interruption. A separate guard stops the group if the kernel exits or restarts during an agent run. Closing a browser tab can leave the kernel running. Processes that start a separate session and commands running inside a remote sandbox can outlive the local CLI. On Windows the runner stops only the CLI itself while the kernel is alive.

## Pi in Docker Sandbox

Install [Docker Sandboxes](https://docs.docker.com/ai/sandboxes/) on the Jupyter host.

Use an empty, dedicated workspace. Run these commands from the NVFLARE checkout. Add `--profile` with the approved name to `sbx create` if your host requires one.

```bash
export NVFLARE_PI_WORKSPACE="$HOME/nvflare-pi"
export NVFLARE_PI_SANDBOX=nvflare-pi
mkdir -p "$NVFLARE_PI_WORKSPACE"
sbx create --name "$NVFLARE_PI_SANDBOX" --skills off shell "$NVFLARE_PI_WORKSPACE"
sbx exec -w /tmp "$NVFLARE_PI_SANDBOX" npm install -g --ignore-scripts @earendil-works/pi-coding-agent@0.85.0
sbx exec -i -u root "$NVFLARE_PI_SANDBOX" sh -c 'cat > /opt/nvflare-pi-scope.ts' < nvflare/tool/agent/pi_scope.ts
```

When updating an existing sandbox, repeat the final command above to refresh the guard.

For a persistent sandbox login, check `sbx exec "$NVFLARE_PI_SANDBOX" pi --offline --list-models kimi-k3` and make sure GNU `timeout` is available. The integration was exercised with Pi 0.85.0 and Docker Sandboxes 0.43.0. Keep credentials outside the shared workspace. Start Jupyter with the two exported variables or set them in the notebook as shown above.

To use an existing sandbox login or supply a session key, run this in a cell after setting the sandbox and workspace.

```python
from nvflare.tool.notebook import sign_in_to_pi

sign_in_to_pi()
```

The helper first checks the sandbox login. If none is configured, it looks for `NV_INFERENCE_HUB_API_KEY` on the Jupyter host, then an existing `nvidia-inference` API key in the host Pi CLI. Otherwise it prompts privately. Leave the prompt empty to cancel. An unrelated `NVIDIA_API_KEY` is never substituted.

To explicitly reuse an API key from another trusted Docker sandbox, run `sign_in_to_pi(from_sandbox="your-sandbox")` instead. Only the specified source is queried for that provider's API key. Use this option only if you trust both sandboxes and the Jupyter host.

Rerun the prompt cell after signing in or changing the sandbox or shared folder. A supplied key is held in kernel memory and passed by environment variable to Docker for the selected sandbox's Pi checks and runs. Processes with access to those environments can read it. The session uses a separate temporary Pi profile for `nvidia/moonshotai/kimi-k3` at `https://inference-api.nvidia.com/v1`. Its model catalog contains a variable reference. No key is written to the shared project, profile, notebook source or command. Restart the kernel to discard the session key. A local check cannot confirm that the provider will accept the key or grant model access.

**Optional persistent login.** If you already configured your approved `nvidia-inference` catalog in the sandbox's `~/.pi/agent/models.json`, you can sign in there directly. Replace `nvflare-pi` if you changed the sandbox name.

```bash
sbx exec -it -w /tmp nvflare-pi pi --offline --no-extensions --no-skills
```

In Pi, enter `/login nvidia-inference` and provide the key at the private prompt. Keep the key out of notebook cells and the shared folder. Exit Pi and click **Run with Pi** again. The notebook does not need a kernel restart.

Pi processes prompts only inside Docker via `sbx exec`, with the shared project as its working directory. The optional sign-in helper can query the host Pi CLI for its saved API key. Pi loads the project's `.agents/skills` and the file guard, with only read, list, write and edit tools enabled. The guard checks paths and symlinks. Keep the sandbox dedicated and avoid concurrent edits. Model requests still use the network. Interrupting the local CLI can disconnect it while Pi continues for up to 15 minutes. Use `sbx stop "$NVFLARE_PI_SANDBOX"` to stop the dedicated sandbox if needed. Review generated code before running it on the host.

## Install NVFLARE skills in your own project

Run the following from the project folder with Node.js 22.20.0 or newer. Use a trusted checkout and project, replace the example path and keep the `-a` flags for your agents. The `-y` option accepts installer prompts.

```bash
npx skills@1.11.0 add "/path/to/NVFlare/skills" --skill '*' -a pi -a devin -a codex -a claude-code -y
npx skills@1.11.0 list
```

Pi, Devin and Codex can use `.agents/skills`. The installer can also link skills under `.devin/skills` and `.claude/skills`. For Pi, choose a project under the shared workspace. The host list may omit Pi if it is installed only inside Docker. Check `.agents/skills/nvflare-shared/SKILL.md` in the shared project. Devin can list project skills with `devin skills list`.

## Draft a query for review

Put an approved schema in `./discovery/schema.sql`. Keep live database credentials and private data out of the project and the kernel environment.

```python
from nvflare.tool.notebook import agent_panel

drafts = []
prompt = "Use schema.sql to draft a SELECT query counting samples by site. Return the SQL without running it."
agent_panel(prompt, project_dir="./discovery", on_result=drafts.append)
```

Run the cell to display the enabled agent buttons. Edit the prompt and rerun the cell to update it. Clicking one button runs that CLI and shows its activity. When the CLI finishes successfully with a text response, the callback appends it to `drafts`. Pi can retry a failed request automatically. If retries fail or the final response hits the model output limit, the notebook stops and leaves `drafts` unchanged. Check that a new draft was added before inspecting `drafts[-1]` in another cell. Review it before use. The prompt alone cannot enforce read-only access.

**See the terminal command** shows how to use the same CLI in a POSIX shell. Running it starts another session in the same project and may incur charges. Activate the same Python environment and use a saved CLI login. For Devin, paste your prompt into the interactive CLI. It inherits your terminal environment and workspace settings. The other examples pass only `HOME`, `PATH` and the optional simulator workspace. They omit API keys, callback credentials and other settings, so authentication or model selection may differ. The subshell leaves your working directory and environment unchanged. When Pi uses a notebook session key, the panel hides the terminal example because the shell cannot use that temporary login. Use a saved sandbox login to run Pi from a terminal.

## Change how an agent signs in

Codex and Claude Code can use an existing CLI login or environment credentials. To enter a temporary key privately, call `use_api_key("codex")` or `use_api_key("claude")` from `nvflare.tool.notebook`. Submit a blank value to clear that override.

To supply a fresh credential on each click, replace just the credential provider. This example uses the optional Python package `keyring` with an existing credential stored under service `nvflare` and username `codex`. A team can substitute a call to its secret manager.

```python
from dataclasses import replace

import keyring

from nvflare.tool.notebook import CODEX


def credentials(name):
    return {"CODEX_API_KEY": keyring.get_password("nvflare", name)}

team_codex = replace(CODEX, credential_provider=credentials)
agent_panel(prompt, "./discovery", harnesses=[team_codex], on_result=drafts.append)
```

The credential callback receives the selected harness name and returns a mapping of environment variable names to secret strings. Return `{}` to leave sign-in to the CLI. The runner passes a limited set of runtime and CLI settings, plus the selected credentials. Commands launched by the agent may inherit those credentials. If your setup relies on other environment variables, check your CLI's authentication and network settings before use.

Keep secrets out of prompts, command arguments, files and outputs. The runner masks exact credential values before shortening activity previews. If a credential appears in generated files or output, inspect the project privately and rotate the exposed key. Environment filtering does not restrict access to files or services available to your user account.

The notebook passes Hugging Face offline flags and cache locations to local subprocesses. If you set `HF_HOME`, the defaults are `$HF_HOME/hub` for models and `$HF_HOME/datasets` for datasets. You can override these independently with `HF_HUB_CACHE` (or the older `HUGGINGFACE_HUB_CACHE`) and `HF_DATASETS_CACHE`. The notebook excludes `HF_HOME` and Hub tokens from the inherited environment.

Hugging Face offline settings govern model downloads. A coding agent may still contact its own provider.

## Run from Python outside Jupyter

Use `run_coding_agent` to return the response directly. This call starts Codex immediately.

```python
from nvflare.tool.agent.coding_agent_harness import CODEX
from nvflare.tool.agent.coding_agent_runner import run_coding_agent

prompt = "Use schema.sql to draft a SELECT query counting samples by site. Return the SQL without running it."
draft = run_coding_agent(prompt, harness=CODEX, project_dir="./discovery")
```
