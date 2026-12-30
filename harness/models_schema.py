"""Pydantic data models for configs, tasks, model responses, evaluations, and runs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class ModelDefaults(BaseModel):
    temperature: float | None = 0.7
    top_p: float | None = None
    max_tokens: int = 8192
    use_max_completion_tokens: bool = False
    timeout_seconds: int = 240
    extra_body: dict[str, Any] = Field(default_factory=dict)


class ModelCapabilities(BaseModel):
    tools: bool = True
    reasoning: bool = False
    vision: bool = False
    context_window: int = 128000


class ModelConfig(BaseModel):
    name: str
    display_name: str = ""
    provider: Literal["openai_compat", "anthropic", "gemini", "custom"] = "openai_compat"
    base_url: str | None = None
    model: str
    aliases: list[str] = Field(default_factory=list)
    api_key_env: str | None = None
    api_key: str | None = None  # Populated at runtime from .env / .env.local / shell env
    batch_api: Literal["openai", "openrouter", "gemini"] | None = None
    batch_model: str | None = None
    batch_max_tokens: int | None = None
    extra_headers: dict[str, str] = Field(default_factory=dict)
    defaults: ModelDefaults = Field(default_factory=ModelDefaults)
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    notes: str = ""
    config_dir: Path | None = Field(default=None, exclude=True)

    @property
    def label(self) -> str:
        return self.display_name or self.name


class TokenUsage(BaseModel):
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


class TaskDefinition(BaseModel):
    id: str
    title: str
    suite: str
    difficulty: Literal["standard", "hard", "frontier"] = "hard"
    artifact_type: ArtifactType = "text"
    eval_modes: list[str] = Field(default_factory=lambda: ["auto"])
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
    max_turns: int = 8
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_seconds: int = 240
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
    trial_pass_rate: float | None = None


class RunManifest(BaseModel):
    run_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    models: list[str] = Field(default_factory=list)
    suites: list[str] = Field(default_factory=list)
    task_ids: list[str] = Field(default_factory=list)
    seed: int = 0
    challenge_pairs: dict[str, str] = Field(default_factory=dict)
    task_fingerprints: dict[str, str] = Field(default_factory=dict)
    output_budgets: dict[str, dict[str, int]] = Field(default_factory=dict)
    model_ids: dict[str, str] = Field(default_factory=dict)
    trials: int = 1
    judge_models: list[str] = Field(default_factory=list)
    notes: str = ""
    model_summaries: dict[str, Any] = Field(default_factory=dict)
