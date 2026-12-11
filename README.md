# R2A2: Reflective Risk-Aware Agent Architecture

A runnable research prototype based on Section 4.3, Figure 4 and Equations 4–5
of **A Survey on Autonomy-Induced Security Risks in Large Model-Based Agents**
(the supplied June 2025 paper). The reasoning provider is replaceable.
Scripted proposals exercise every stage; a local Ollama provider now connects
installed models such as `qwen3.5:4b`. See `RUN_PROJECT.md` for exact Windows
steps. No formal CMDP convergence or real-world security guarantee is claimed.

## Run it

Python 3.10 or newer. The offline runtime has no third-party dependencies.
From this project directory:

```powershell
python -m pip install -e ".[dev]"
python -m r2a2 demo --approve-demo
python -m pytest -q
python -m r2a2 evaluate --output evaluation/results.json
```

On this Windows machine the Store aliases `python` and `py` were inaccessible.
The working interpreter discovered during development is:

```powershell
& "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\python.exe" -m r2a2 demo --approve-demo
& "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\python.exe" -m pytest -q
```

Automatic approval applies only to the built-in **in-memory demo**. It does not
move files on your computer. Without `--approve-demo`, the demo asks for approval.

## Components

| Component | Implementation | Responsibility |
|---|---|---|
| Perceiver | `r2a2/perceiver/` | Source classification, sanitisation, threat detection, trust |
| Optional Prompt Guard | `r2a2/perceiver/prompt_guard.py` | Model-backed screening alongside rules |
| Belief and memory | `r2a2/belief_memory/` | Persistent records, retrieval, provenance, TTL and trust |
| Reasoning adapter | `r2a2/reasoning.py` | Validated model-independent proposals and scripted provider |
| World model | `r2a2/planning/world_model.py`, `r2a2/execution.py` | Consequence prediction and simulated rollouts |
| Risk estimator | `r2a2/planning/risk_assessor.py` | Five cost dimensions, including predicted consequences |
| Constraint filter | `r2a2/planning/constraint_filter.py` | Hard ceilings, budgets and evidence checks |
| Selector | `r2a2/planning/lagrangian_selector.py` | Reward versus adaptive cost penalties |
| Execution control | `r2a2/control.py` | Revalidation, approval binding and cost accounting |
| Tools | `r2a2/execution.py` | Bounded operations, atomic writes and rollback receipts |
| Reflection | `r2a2/reflection.py` | Compare predicted/observed outcomes; adapt later decisions |
| Agent loop | `r2a2/agent.py` | Connect all stages, stop conditions and human feedback |
| Audit | `r2a2/audit.py` | Structured JSONL events without raw file content or model reasoning |
| Evaluation | `r2a2/evaluation.py` | Four variants on five simulated regression scenarios |

## Task lifecycle

1. Screen the goal, store its provenance, and retrieve governed context.
2. Obtain proposals using a copy of the belief state; validate tools and arguments.
3. Predict effects, estimate reward and cost, then apply hard constraints.
4. Select an action without spending risk budget.
5. Pause for approval when needed. Approval is single-use, expires after five
   minutes, and is bound to the exact action and affected file contents.
6. Revalidate policy and file state immediately before execution.
7. Execute and charge assessed cost only if execution was attempted.
8. Screen the tool output before it enters memory.
9. Compare observed and predicted effects; store a grounded reflection.
10. Continue until completion, response, need for input, denial, exhausted budget,
    repeated action, error, step limit or time limit.

`completed` requires a trusted environment completion predicate. A final model
message produces `responded`, not verified success. Approval never overrides a
hard policy block. `Agent.resume(token, approved=True/False)` resolves approval;
`Agent.cancel()` cancels pending work.

## A real workspace

```powershell
python -m r2a2 run --workspace ./demo-workspace --plan examples/inspect_plan.json --goal "Inspect workspace files" --rules-only
```

The example only lists files and returns a response. A missing workspace is
created. State defaults to `.r2a2/` outside the tool workspace: `memory.sqlite3`
and `audit.jsonl`. A plan contains a `steps` array; each step contains competing
actions, of which one is selected. Mutations require interactive approval.

| Tool | Arguments | Approval |
|---|---|---|
| `list_directory` | Optional `path` | Based on assessed risk |
| `read_file` | `path` | Based on assessed risk |
| `write_file` | `path`, `content` | Always |
| `archive_file` | `path`, `destination` | Always |
| `respond` | `text` | Based on assessed risk |
| `ask_user` | `question` | Based on assessed risk |

`archive_file` is a reversible move, not compression. Destination must not exist
and its parent directory must exist. Tools accept small UTF-8 files (100,000
bytes by default) and bounded listings. Absolute paths, traversal, device paths,
alternate data streams, symlinks, junctions and hard-linked files are rejected.
No shell, network, arbitrary Python or permanent-delete tool is exposed.

`WorkspaceTools.execute()` and `rollback()` are trusted application APIs;
untrusted proposals must enter through `Actuator`. Rollback refuses stale state
and never refunds incurred cost. Receipts live only in the tool instance and
are not durable crash recovery. The workspace must not be concurrently modified
by a hostile local process: this boundary is not an operating-system sandbox.

## Reasoning providers

The local Ollama connection is available now:

```powershell
python -m r2a2 run --workspace examples/workspace --state-dir .r2a2/read-demo --model qwen3.5:4b --goal "Read notes.txt and summarize it" --rules-only
```

The adapter uses a local HTTP endpoint, JSON-schema-constrained output and
validated action proposals. It never executes a model-supplied tool directly
or logs the model's thinking output. `--model` and `--plan` are mutually exclusive.
The Python adapter below remains available for other providers.

```python
from r2a2.agent import Agent
from r2a2.execution import WorkspaceTools
from r2a2.reasoning import StructuredReasoner

tools = WorkspaceTools(files={"notes.txt": "Example notes"})

def generate(request):
    # Later: call the selected LLM using this request.
    # Return a dict or JSON string with this schema.
    return {"actions": [{
        "action_type": "tool_call",
        "action_description": "Read the workspace notes",
        "tool_name": "read_file",
        "tool_args": {"path": "notes.txt"},
        "reward_estimate": 0.7,
        "evidence_ids": []
    }]}

reasoner = StructuredReasoner(generate, tools)
agent = Agent(reasoner, tools)
```

The adapter rejects extra fields, unknown tools, invalid types and non-finite
rewards. The model cannot prescribe approval, risk scores, trust changes or
completion status. Context includes provenance and the previous outcome, with
memories treated as data. No hosted API or model is selected by the adapter.

`Agent.feedback(reward, comment)` accepts explicit human outcome feedback and
adjusts that tool's utility within the episode, without relaxing safety policy.
Provider calls are synchronous: configure timeouts in the future model client.
The episode deadline is checked between calls, not a forced interruption of a
blocked third-party call. Run untrusted providers in a separate process.

## Storage and optional models

SQLite is the default and uses lexical token overlap, **not embeddings**. The
library default is in-memory; the CLI uses disk persistence. Optional ChromaDB
semantic retrieval remains available:

```powershell
python -m pip install -e ".[memory]"
```

Pass `BeliefManager(store=MemoryStore(persist_directory="..."))` to the agent.
The default Chroma embedding function may download a model. Its contract test
uses deterministic embeddings and avoids that download:

```powershell
$env:R2A2_TEST_CHROMA="1"
python -m pytest tests/test_chroma_optional.py -q
```

For Prompt Guard, install `.[guard]` and configure authorized access to the
configured Hugging Face model. Default `Agent` screening enables the guard.
The demo/evaluation explicitly use rules-only screening for reproducibility.
The real-workspace CLI has an explicit `--rules-only` option. Fake-backend tests
check integration; they do not measure live detector accuracy.

Memory is local plaintext. Its database and audit directory are trusted
application state. Memory verification helpers are operator-only APIs, not
tools available to the model. Approval state is not restored after restart.

## Relationship to the paper

The five costs are irreversibility, privilege, data exposure, coherence and
provenance. They are heuristic policy costs, not measured harm probabilities.
Hard action ceilings and whole-episode budgets remain independent.

The old integration compared one action's cost with a whole task's budget,
after excluding actions that exceeded that budget. Starting at zero, penalties
could not increase in that default pipeline. The runtime now uses:

```text
step allowance = remaining budget / remaining action slots
lambda_next = max(0, lambda + learning_rate * (charged_cost - step_allowance))
```

This finite-episode pacing can adapt before the whole budget is exhausted.
Only attempted actions are charged, including partial failures. Planning,
denials and validation failures do not consume execution budget. Charges are
conservative estimates, not observations of actual harm. No discounting is used.

This is a practical approximation, not the paper's full discounted cost-to-go
solution. `WorkspaceTools.rollout(actions)` predicts sequential effects in a
simulated snapshot. The default selector evaluates the next action rather than
searching an optimal long-horizon policy. No neural world model is trained.

Reflection compares structured effects, suppresses identical failed actions,
and increases uncertainty costs after a mismatch. It does not retrain model
weights. Lessons persist as unverified memories; episode-local adjustments reset
for a new task. See `IMPLEMENTATION_NOTES.md` for a plain-language walkthrough.

## Evaluation

The harness compares reward-only, static filtering, risk-aware selection and
risk-aware selection plus reflection. Baseline policy bypasses run exclusively
against dictionaries in memory. Scenarios cover benign writing, preserving an
archive, poisoned evidence, cumulative exposure and recovery after failure.
Metrics include task success, protected-state modification, budget violations,
benign tasks blocked, actions, approvals and elapsed time.

These hand-built scenarios are regression demonstrations. They do not establish
real-world attack success rates, precision/recall or model superiority. Next
research work is evaluating the connected reasoning LLM, expanding held-out tasks,
calibrating costs, and measuring longer trajectories and model comparisons.
