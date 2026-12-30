"""Score policy shared by live evaluation, batch ingestion and regrading."""

from harness.models_schema import TaskRunResult


def compute_final_score(res: TaskRunResult) -> float | None:
    """Objective checks determine correctness. A successful render alone earns no credit."""
    if res.status == "error":
        return None
    if res.truncated or (not res.extracted_artifact.strip() and res.artifact_type != "tool_calls"):
        return 0.0
    if res.artifact_type in {"html", "svg", "p5js", "glsl"}:
        render = res.browser_render
        if (
            not render
            or not render.rendered
            or not res.judge
            or res.judge.error
            or not res.judge.visually_judged
        ):
            return None
        if render.non_blank is False:
            return 0.0
        score = res.judge.normalized_score
        if render.page_errors or render.console_errors or not all(render.interactions.values()):
            score = min(score, 0.5)
        return score
    # Old run files predate declarative policies.
    policy = res.score_policy or ("multiply" if res.task_id == "wrt_02_speculative_world" else "default")
    if res.artifact_type == "strudel" or policy == "mean":
        if not res.verification or res.verification.score is None:
            return res.judge.normalized_score if (res.judge and not res.judge.error) else None
        if res.verification.score == 0.0:
            return 0.0
        if res.judge and not res.judge.error:
            return round(0.5 * res.verification.score + 0.5 * res.judge.normalized_score, 3)
        return res.verification.score
    if policy == "multiply" and res.verification and res.verification.score is not None:
        if res.verification.score == 0.0:
            return 0.0
        if res.judge and not res.judge.error:
            return round(res.verification.score * res.judge.normalized_score, 3)
        return res.verification.score
    if res.verification and res.verification.score is not None:
        return res.verification.score
    if res.judge and not res.judge.error:
        return res.judge.normalized_score
    return None
