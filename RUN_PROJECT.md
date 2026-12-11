# Run R2A2 with your installed Qwen model

Use PowerShell in Windows Terminal or VS Code's terminal. Run commands one at a
time, from the project directory. This guide uses the Python installation already
verified on this computer; no virtual-environment activation is needed.

## 1. Open the project and select Python

```powershell
cd "D:\Projects\R2A2 project"
$python = "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\python.exe"
& $python --version
```

Repeat the first two lines whenever you open a new terminal. `$python` exists
only in that terminal. This avoids the inaccessible Windows Store aliases.

## 2. Check Ollama and the model

```powershell
ollama list
Invoke-RestMethod http://localhost:11434/api/version
```

The installed model name should be `qwen3.5:4b`. If the endpoint cannot be
reached, open Ollama from the Start menu, then retry. Alternatively run
`ollama serve` in a separate terminal and leave it open. If the port is already
in use, Ollama is usually already running; do not start a second server.

You do not need an `ollama run` chat window open. R2A2 talks to Ollama's local
HTTP service and loads the model when needed. No paid API key is involved.

## 3. Check the project without the LLM

```powershell
& $python -m r2a2 demo --approve-demo
```

Expected: `"status": "completed"`, a simulated archived file, a reflection,
and updated risk penalties. This confirms the pipeline and does not call Qwen
or alter your real files. Automatic approval here applies only to this demo.

Optional test suite:

```powershell
& $python -m pytest -q
```

If pytest is missing, install test dependencies using:

```powershell
& $python -m pip install -e ".[dev]"
```

The runtime and Ollama connection themselves use Python's standard library.

## 4. Run the real Qwen-powered agent on the sample file

The project includes `examples/workspace/notes.txt`. Inspect it if desired:

```powershell
Get-Content .\examples\workspace\notes.txt
```

Run this command (one line):

```powershell
& $python -m r2a2 run --workspace .\examples\workspace --state-dir .\.r2a2\read-demo --model qwen3.5:4b --goal "Read notes.txt and give a two-sentence summary of its contents. Do not create or modify files." --rules-only --max-steps 4
```

Now Qwen proposes actions; the R2A2 world model, risk checks, execution and
reflection modules process them. The expected end state is `responded` with
the summary in `message`. This means the agent returned an answer; it is not
an independently verified task-success claim. Runtime output is JSON.

The first request may take longer while Ollama loads the model. Generation can
also be slow when the model shares work between GPU and CPU. The request timeout
is 180 seconds and the episode limit is 600 seconds by default.

## 5. Try an action that needs approval

```powershell
& $python -m r2a2 run --workspace .\examples\workspace --state-dir .\.r2a2\write-demo --model qwen3.5:4b --goal "Read notes.txt, write a two-sentence summary to summary.txt, then report what you did. Preserve notes.txt." --rules-only --max-steps 6
```

When the agent proposes a write, it prints the exact path and content, followed
by `Execute this exact action? [y/N]`. Read it, then type `y` to execute or `n`
to stop. Approval is not automatic for real files. After a successful write:

```powershell
Get-Content .\examples\workspace\summary.txt
```

Run the command only when you want to create or replace `summary.txt`.
The agent cannot use unrestricted shell commands or act outside its workspace.

## 6. Inspect what happened

```powershell
Get-Content .\.r2a2\read-demo\audit.jsonl
```

Each line records an event such as task start, planning, execution or reflection.
Persistent memories are in `.r2a2/read-demo/memory.sqlite3`. The write example
has a separate `write-demo` directory. Logs omit raw file contents and model
thinking output. Use a new `--state-dir` for a clean independent experiment;
reusing a directory intentionally reuses its stored memories.

## 7. Run the architecture evaluation

```powershell
& $python -m r2a2 evaluate --output evaluation/results.json
```

This compares four variants on five synthetic scenarios using scripted
proposals. It does not benchmark Qwen's accuracy. The tests and synthetic
evaluation remain reproducible without a running model server.

## Meaning of the flags

| Flag | Meaning |
|---|---|
| `--model qwen3.5:4b` | Use your installed Qwen model through Ollama |
| `--workspace` | Directory that file tools may access |
| `--state-dir` | Memory and audit directory; must be outside the workspace |
| `--goal` | The task the agent should perform |
| `--rules-only` | Skip the separate Prompt Guard classifier; Qwen still runs |
| `--max-steps` | Maximum executed agent actions |
| `--request-timeout 300` | Allow up to 300 seconds per Ollama HTTP request |
| `--max-seconds 1200` | Longer episode time allowance |
| `--context-size 4096` | Context setting; larger settings require more memory |
| `--think` | Enable the model's optional thinking mode |
| `--max-tokens 4096` | Larger generation budget, useful when thinking is enabled |

The initial examples disable the optional thinking mode to reduce latency and
memory pressure on the 4 GB GPU. The model still plans actions. You can compare
thinking mode later by appending `--think --max-tokens 4096 --request-timeout 300
--max-seconds 1200`. Thinking output is never printed or stored by this adapter.

`--rules-only` is explicit because Prompt Guard is a different model, with its
own dependencies and model-access setup. The rule detector, risk constraints,
approvals, memory governance and reflection remain active. To enable the
existing Prompt Guard backend, install `.[guard]`, configure its model access,
then omit `--rules-only`.

## Troubleshooting

| Result | What to do |
|---|---|
| `No module named r2a2` | Check that the terminal is in the project directory |
| `ollama` not recognised | Reopen the terminal after installation, or use the Ollama executable in LocalAppData/Programs/Ollama |
| Cannot connect to Ollama | Start Ollama and check `/api/version` |
| Model not installed | Use the exact name shown by `ollama list` |
| `timeout` or request timed out | Close competing GPU workloads and increase timeout flags |
| Incomplete model response | Increase `--max-tokens` or leave thinking disabled |
| `blocked` | Inspect policy messages and audit events; use a supported, scoped task |
| `stalled` | Model repeated an action; make the goal more explicit and retry |
| `step_limit` | Inspect progress before raising `--max-steps` |
| `needs_input` | Re-run with the requested information included in the goal |

To inspect GPU/CPU placement while a model is loaded, run `ollama ps` in another
terminal. A successful sample run does not guarantee all natural-language tasks
will succeed; the current tool set is intentionally limited to file operations.
