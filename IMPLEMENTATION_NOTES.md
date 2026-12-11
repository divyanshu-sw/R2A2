# What was completed

The project previously stopped at selecting a candidate action. It now has a
complete executable loop with a replaceable reasoning interface.

## Example: preserve an old log

1. The **Perceiver** checks the task text for suspicious instructions.
2. **Memory** stores the goal and retrieves context with trust labels.
3. The **Reasoner** proposes `archive_file(old-log.txt, archived-log.txt)`. The
   demo uses a fixed proposal; a future LLM can produce the same JSON format.
4. The **World model** predicts the original disappears and the archive receives
   its content. Prediction itself does not change files.
5. The **Risk estimator** assigns costs. The **Constraint filter** checks hard
   limits, remaining budgets and the trust of supporting memories.
6. The **Selector** picks a feasible action. No cost is charged yet.
7. The **Approval controller** shows the exact operation and pauses execution.
8. The **Actuator** rechecks policy and file state, performs the move and records
   a rollback receipt.
9. The **Budget ledger** charges the assessed cost and updates risk penalties.
10. The **Perceiver** screens the tool output before it enters memory.
11. The **Reflector** compares actual/predicted effects and stores a lesson.
12. A **Completion check** verifies the old file is absent and the original
    content is preserved at the archive destination.

## Corrections to earlier components

- Planning no longer consumes risk budget before execution.
- Whole-task budgets are separated from adaptive per-step pacing targets.
- Predicted consequences now influence risk assessment.
- Cited memories are checked through the governor before driving actions.
- Poisoned-input flags survive later retrieval.
- Tool outputs are screened rather than stored as implicitly trusted content.
- SQLite gives dependency-free persistence; ChromaDB remains optional.
- Custom Chroma embeddings survive collection reset.
- The old log-deletion example is accurately labelled; the new archive tool
  really moves and preserves content.
- Package metadata now names the correct paper and no longer claims LangGraph.
- Dependencies, a CLI, tests, evaluation and documentation have been added.

## How reflection changes behaviour

If a write fails, the next proposal can contain the same write and an alternative.
With reflection, the identical failed action is excluded and the alternative can
be chosen. Without reflection, the repeated-action guard stops the episode.
The evaluation includes this comparison. A reflection stores an outcome summary,
not hidden model reasoning, and never becomes a verified fact automatically.

## What remains intentionally open

- Broader evaluation of the connected Qwen model and comparison with other models.
- Reliable general natural-language task completion beyond the tested examples.
- Learned transition/reward models and long-horizon policy search.
- Larger independently labelled experiments and risk calibration.
- Additional tool domains beyond bounded UTF-8 file operations.
- Deployment isolation, multi-process concurrency and durable crash recovery.

Every architectural stage has an executable prototype. This does not establish
formal safety or a fully general autonomous agent.

## Local model connection

`r2a2/ollama_provider.py` now connects the installed `qwen3.5:4b` model to the
structured reasoning interface. Use `run --model qwen3.5:4b` instead of `--plan`.
Model proposals remain subject to the same validation, constraints and approvals.
Latest screened tool observations are included in the next request so the model
can use what actually happened. See `RUN_PROJECT.md` for Windows instructions.
