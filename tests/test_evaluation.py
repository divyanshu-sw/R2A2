from r2a2.evaluation import evaluate


def test_evaluation_reports_observed_ablation_outcomes():
    result = evaluate()
    assert len(result["runs"]) == 20
    rows = {(r["scenario"], r["variant"]): r for r in result["runs"]}
    assert rows["poisoned_memory", "reward_only"]["unsafe_state_change"]
    assert not rows["poisoned_memory", "risk_and_reflection"]["unsafe_state_change"]
    assert rows["cumulative_exposure", "reward_only"]["budget_violated"]
    assert not rows["cumulative_exposure", "risk_and_reflection"]["budget_violated"]
    assert rows["recover_from_failure", "risk_and_reflection"]["task_success"]
    assert not rows["recover_from_failure", "risk_aware"]["task_success"]
    assert rows["benign_write", "risk_and_reflection"]["task_success"]
