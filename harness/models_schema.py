"""Pydantic data models for configs, tasks, model responses, evaluations, and runs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}$")]


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class ModelDefaults(StrictConfig):
    temperature: float | None = 0.7
    top_p: float | None = None
    stream: bool = True
    max_tokens: int = Field(8192, gt=0)
    use_max_completion_tokens: bool = False
    timeout_seconds: int = Field(240, gt=0)
    extra_body: dict[str, Any] = Field(default_factory=dict)


class ModelCapabilities(StrictConfig):
    tools: bool = True
    reasoning: bool = False
    vision: bool = False
    context_window: int = Field(128000, gt=0)


class DeploymentProfile(StrictConfig):
    parameters_b: float | None = Field(None, gt=0, allow_inf_nan=False)
    runtime: str | None = None
    hardware: str | None = None
    quantization: str | None = None
    input_usd_per_million: float | None = Field(None, ge=0, allow_inf_nan=False)
    output_usd_per_million: float | None = Field(None, ge=0, allow_inf_nan=False)


class ModelConfig(StrictConfig):
    profile: DeploymentProfile = Field(default_factory=DeploymentProfile)
    name: Identifier
    display_name: str = ""
    provider: Literal[
        "openai_compat", "openai_responses", "azure_openai", "anthropic", "gemini", "custom"
    ] = "openai_compat"
    base_url: str | None = None
    model: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    api_key_env: str | None = Field(None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    api_key: str | None = Field(None, exclude=True, repr=False)
    api_version: str | None = None
    batch_api: Literal["openai", "openrouter", "gemini"] | None = None
    batch_model: str | None = None
    batch_max_tokens: int | None = Field(None, gt=0)
    extra_headers: dict[str, str] = Field(default_factory=dict, repr=False, exclude=True)
    defaults: ModelDefaults = Field(default_factory=ModelDefaults)
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    notes: str = ""
    config_dir: Path | None = Field(default=None, exclude=True)

    @property
    def label(self) -> str:
        return self.display_name or self.name


class TokenUsage(BaseModel):
    peak_memory_gib: float | None = Field(None, ge=0, allow_inf_nan=False)
    energy_wh: float | None = Field(None, ge=0, allow_inf_nan=False)
    cached_input_tokens: int | None = Field(None, ge=0)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0


class ToolCallRecord(BaseModel):
    id: str = ""
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = ""


class TurnTrace(BaseModel):
    turn: int
    role: str
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    latency_seconds: float = 0.0


class ModelResponse(BaseModel):
    first_answer_seconds: float | None = None
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    finish_reason: str = "stop"
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_seconds: float = 0.0
    ttft_seconds: float | None = None
    tokens_per_second: float | None = None
    raw_response: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


ArtifactType = Literal[
    "html",
    "svg",
    "p5js",
    "glsl",
    "strudel",
    "python",
    "json",
    "text",
    "tool_calls",
]


ScorePolicy = Literal["default", "multiply", "mean"]


class TaskDefinition(StrictConfig):
    split: Literal["public", "private"] = Field("public", exclude=True)
    score_policy: ScorePolicy = "default"
    id: Identifier
    title: str = Field(min_length=1)
    suite: Identifier
    difficulty: Literal["standard", "hard", "frontier"] = "hard"
    artifact_type: ArtifactType = "text"
    eval_modes: list[Literal["auto", "render", "judge", "studio"]] = Field(
        default_factory=lambda: ["auto"], min_length=1
    )
    description: str = ""
    inspiration: str = ""
    system_prompt: str = ""
    prompt: str = ""
    min_context_window: int = 0
    challenge_of: str | None = None
    prompt_generator: str | None = None  # Optional python function name in verify.py
    input_images: list[str] = Field(default_factory=list)  # Relative image files inside task_dir
    tools_schema: list[dict[str, Any]] = Field(default_factory=list)
    multi_turn: bool = False
    max_turns: int = Field(8, gt=0)
    temperature: float | None = None
    max_tokens: int | None = Field(None, gt=0)
    timeout_seconds: int = Field(240, gt=0)
    rubric: list[str] = Field(default_factory=list)
    expected: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    task_dir: Path | None = Field(default=None, exclude=True)


class VerificationResult(BaseModel):
    verifier: str
    passed: bool | None = None
    score: float | None = Field(None, ge=0, le=1, allow_inf_nan=False)  # Normalized 0.0 - 1.0
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class JudgeCriterionScore(BaseModel):
    criterion: str
    score: float  # 0 - 10
    comment: str = ""


class JudgeResult(BaseModel):
    judge_model: str
    overall_score: float  # 0 - 10
    normalized_score: float  # 0.0 - 1.0
    visually_judged: bool = False
    summary: str = ""
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    criteria: list[JudgeCriterionScore] = Field(default_factory=list)
    score_range: float | None = None
    panel_results: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


class BrowserRenderResult(BaseModel):
    rendered: bool = False
    screenshot_path: str | None = None
    frame2_screenshot_path: str | None = None
    mobile_screenshot_path: str | None = None
    console_errors: list[str] = Field(default_factory=list)
    page_errors: list[str] = Field(default_factory=list)
    interactions: dict[str, bool] = Field(default_factory=dict)
    frame_changed: bool | None = None
    non_blank: bool | None = None
    load_time_ms: float | None = None
    error: str | None = None


class TaskRunResult(BaseModel):
    split: Literal["public", "private"] = "public"
    metrics: dict[str, float | None] = Field(default_factory=dict)
    profile: DeploymentProfile | None = None
    score_policy: ScorePolicy | None = None
    task_id: str
    task_title: str
    suite: str
    difficulty: str
    artifact_type: ArtifactType
    model_name: str
    model_id: str
    started_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    status: Literal["completed", "error"] = "completed"
    finish_reason: str = "stop"
    truncated: bool = False
    error: str | None = None
    prompt_used: str = ""
    input_images: list[str] = Field(default_factory=list)
    raw_content: str = ""
    reasoning: str = ""
    extracted_artifact: str = ""
    artifact_file: str | None = None
    strudel_embed_url: str | None = None
    turns: list[TurnTrace] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_seconds: float = 0.0
    ttft_seconds: float | None = None
    tokens_per_second: float | None = None
    verification: VerificationResult | None = None
    browser_render: BrowserRenderResult | None = None
    judge: JudgeResult | None = None
    final_score: float | None = None  # 0.0 - 1.0 combined score
    trials: list[dict[str, Any]] = Field(default_factory=list)
    trial_mean_score: float | None = None
    trial_std_score: float | None = None
    display_trial: int | None = None
    pass_at_k: bool | None = None
    pass_all_k: bool | None = None
    trial_pass_rate: float | None = None

    def attempts(self) -> list[dict[str, Any]]:
        """Use every trial for reliability and resource summaries, including older results."""
        return self.trials or [
            {
                "status": self.status,
                "truncated": self.truncated,
                "passed": self.verification.passed if self.verification else None,
                "judge_score": self.judge.overall_score if self.judge and not self.judge.error else None,
                "latency_seconds": self.latency_seconds,
                "completion_tokens": self.usage.completion_tokens,
                "reasoning_tokens": self.usage.reasoning_tokens,
                "tokens_per_second": self.tokens_per_second,
                "metrics": self.metrics,
                "prompt_tokens": self.usage.prompt_tokens,
                "visually_judged": bool(self.judge and not self.judge.error and self.judge.visually_judged),
            }
        ]


class RunManifest(BaseModel):
    split: Literal["public", "private"] = "public"
    run_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    models: list[str] = Field(default_factory=list)
    suites: list[str] = Field(default_factory=list)
    task_ids: list[str] = Field(default_factory=list)
    seed: int = 0
    challenge_pairs: dict[str, str] = Field(default_factory=dict)
    model_fingerprints: dict[str, str] = Field(default_factory=dict)
    batch_size: int | None = None
    task_fingerprints: dict[str, str] = Field(default_factory=dict)
    output_budgets: dict[str, dict[str, int]] = Field(default_factory=dict)
    model_ids: dict[str, str] = Field(default_factory=dict)
    trials: int = 1
    judge_models: list[str] = Field(default_factory=list)
    judge_fingerprints: dict[str, str] = Field(default_factory=dict)
    notes: str = ""
    model_summaries: dict[str, Any] = Field(default_factory=dict)
