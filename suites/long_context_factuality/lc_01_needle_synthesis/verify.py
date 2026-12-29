from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from typing import Any

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult

_OFFSETS = [
    timezone.utc,
    timezone(timedelta(hours=-5)),
    timezone(timedelta(hours=1)),
    timezone(timedelta(hours=9)),
]


def _fmt_ts(dt_utc: datetime, tz: timezone) -> str:
    local = dt_utc.astimezone(tz)
    if tz == timezone.utc:
        return local.strftime("%Y-%m-%dT%H:%M:%SZ")
    return local.isoformat(timespec="seconds")


def build_long_context_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    """Generate a deterministic ~68k-char 5-document incident packet requiring 4-hop causal synthesis."""
    rng = random.Random(20261229 + seed)

    services = [
        "auth-gateway", "billing-ledger", "search-indexer", "media-transcoder",
        "notify-relay", "metrics-ingestor", "edge-router", "vault-kms",
        "ledger-reconciler", "session-broker",
    ]
    regions = ["us-west-2", "us-east-1", "eu-central-1", "ap-northeast-1"]
    authors = ["m.chen", "r.patel", "s.kovacs", "d.okafor", "l.novak", "a.sato", "e.lindholm"]

    # Seeded join keys so seed != 0 prevents memorization while preserving exact 4-hop uniqueness.
    if seed == 0:
        affected_shard = "shard-kestrel-09"
        decoy_shard_near = "shard-kestrel-90"
        decoy_shard_init = "shard-falcon-02"
        target_region = "eu-central-1"
        config_profile = "prof-gamma-7"
        config_stream = "stream-eu-billing-07"
        root_cause_commit = "commit-9f7c2e"
        reverted_commit = "commit-7e3d9a"
        hotfix_commit = "commit-b41e09"
        commit_author = "s.kovacs"
        baseline_cap = 256
        misconfigured_cap = 12
    else:
        num = rng.randrange(11, 89)
        affected_shard = f"shard-tern-{num:02d}"
        decoy_shard_near = f"shard-tern-{num + 10:02d}"
        decoy_shard_init = f"shard-falcon-{rng.randrange(10, 40):02d}"
        target_region = rng.choice(["eu-central-1", "ap-northeast-1", "us-west-2"])
        config_profile = f"prof-iota-{rng.randrange(10, 99)}"
        config_stream = f"stream-core-{rng.randrange(100, 999)}"
        root_cause_commit = f"commit-{rng.randrange(0x100000, 0x7fffff):06x}"
        reverted_commit = f"commit-{rng.randrange(0x800000, 0xbfffff):06x}"
        hotfix_commit = f"commit-{rng.randrange(0xc00000, 0xffffff):06x}"
        commit_author = rng.choice(["s.kovacs", "d.okafor", "l.novak", "e.lindholm"])
        baseline_cap = rng.choice([192, 256, 320, 384])
        misconfigured_cap = rng.randrange(8, 37)

    delta = misconfigured_cap - baseline_cap
    incident_dt_utc = datetime(2026, 12, 28, 3, 14, 0, tzinfo=timezone.utc)
    incident_utc_str = _fmt_ts(incident_dt_utc, timezone.utc)

    # -------------------------------------------------------------------------
    # DOCUMENT 1: INCIDENT QUEUE & TRIAGE TICKETS (with 3 decoy incidents + superseded initial suspect)
    # -------------------------------------------------------------------------
    doc_1 = (
        "=== DOCUMENT 1: INCIDENT QUEUE & TRIAGE TICKETS ===\n"
        "Ticket INC-4897 | Opened: 2026-12-27T19:05:00-05:00 | Status: RESOLVED\n"
        "  Summary: Elevated 502 responses on `search-indexer` in `us-west-2` affecting `shard-heron-04`.\n"
        "  Resolution: Traced to expired mTLS leaf certificate in `prof-alpha-1` (`stream-us-search-01`).\n\n"
        "Ticket INC-4905 | Opened: 2026-12-28T03:02:00+01:00 | Status: MONITORING\n"
        f"  Summary: Intermittent 503 timeouts on `notify-relay` originating from `{decoy_shard_near}` in `us-east-1`.\n"
        "  Notes: Do NOT conflate with checkout billing path; `notify-relay` runs on `prof-beta-3` (`stream-us-notify-02`).\n\n"
        f"Ticket INC-4910 | Opened: {_fmt_ts(incident_dt_utc, timezone(timedelta(hours=-5)))} | Severity: SEV-1 | Status: OPEN\n"
        "  Summary: Sustained 503 connection-pool saturation spikes on the checkout `billing-ledger` path.\n"
        f"  Triage Note #1 ({_fmt_ts(incident_dt_utc + timedelta(minutes=2), timezone(timedelta(hours=-5)))}): "
        f"Initial pager heuristic blamed `{decoy_shard_init}` based on elevated tail latency.\n"
        f"  Triage Addendum #2 ({_fmt_ts(incident_dt_utc + timedelta(minutes=5), timezone(timedelta(hours=1)))}): "
        f"SUPERSEDES Note #1. Packet captures confirm `{decoy_shard_init}`, `shard-heron-04`, and `shard-osprey-11` "
        f"are completely healthy (0% 503 rate). The checkout 503 saturation originates EXCLUSIVELY from replica shard "
        f"`{affected_shard}` during the active incident window starting at the INC-4910 open time.\n\n"
        "Ticket INC-4912 | Opened: 2026-12-28T13:10:00+09:00 | Status: OPEN\n"
        "  Summary: Slow cold starts on `media-transcoder` (`shard-osprey-11`) in `ap-northeast-1`.\n"
        "  Notes: Unrelated to checkout 503s; tracked under `prof-delta-4` (`stream-ap-media-04`).\n\n"
    )

    # -------------------------------------------------------------------------
    # DOCUMENT 2: CLUSTER TELEMETRY LOGS (~27k chars, mixed timezone offsets + decoy shards + stale pre-incident log)
    # -------------------------------------------------------------------------
    log_lines = ["=== DOCUMENT 2: CLUSTER TELEMETRY LOGS (MIXED REGIONAL TIMEZONES) ==="]
    base_log_utc = datetime(2026, 12, 28, 1, 30, 0, tzinfo=timezone.utc)
    for i in range(210):
        t_utc = base_log_utc + timedelta(seconds=i * 35)
        tz = _OFFSETS[i % len(_OFFSETS)]
        svc = rng.choice(services)
        reg = rng.choice(regions)
        lat = rng.randint(9, 98)
        code = rng.choice([200, 200, 200, 200, 201, 204, 429])
        req_id = f"req-{rng.randint(100000, 999999)}"
        shard_noise = f"shard-{rng.choice(['heron', 'osprey', 'plover', 'gannet'])}-{rng.randint(10, 99)}"
        log_lines.append(
            f"{_fmt_ts(t_utc, tz)} INFO  service={svc} region={reg} shard={shard_noise} "
            f"req_id={req_id} status={code} latency_ms={lat} pool_used={rng.randint(12, 68)}%"
        )
        if i == 18:
            # Stale PRE-INCIDENT log for affected_shard (01:40:00Z rendered in +09:00) on retired profile!
            stale_ts = _fmt_ts(datetime(2026, 12, 28, 1, 40, 0, tzinfo=timezone.utc), timezone(timedelta(hours=9)))
            log_lines.append(
                f"{stale_ts} INFO  service=billing-ledger region={target_region} shard={affected_shard} "
                "config_profile=prof-delta-4 status=200 latency_ms=21 "
                'msg="pre-migration health check ok before profile cutover"'
            )
        if i == 74:
            # Decoy near-miss shard in us-east-1
            decoy_ts = _fmt_ts(incident_dt_utc + timedelta(minutes=1, seconds=12), timezone(timedelta(hours=-5)))
            log_lines.append(
                f"{decoy_ts} WARN  service=notify-relay region=us-east-1 shard={decoy_shard_near} "
                "config_profile=prof-beta-3 status=503 active_conns=18 "
                'msg="connection pool saturated on notify-relay"'
            )
        if i == 131:
            # Decoy initial-suspect shard with transient 429 (not 503)
            decoy2_ts = _fmt_ts(incident_dt_utc + timedelta(minutes=1, seconds=40), timezone.utc)
            log_lines.append(
                f"{decoy2_ts} WARN  service=billing-ledger region=us-west-2 shard={decoy_shard_init} "
                "config_profile=prof-alpha-1 status=429 active_conns=110 "
                'msg="client rate limit triggered; connection pool healthy"'
            )
        if i == 155:
            # TRUE HOP 2 CLUE: affected_shard during incident window (03:16:08Z rendered in +01:00 -> 04:16:08+01:00)
            clue_ts = _fmt_ts(incident_dt_utc + timedelta(minutes=2, seconds=8), timezone(timedelta(hours=1)))
            log_lines.append(
                f"{clue_ts} WARN  service=billing-ledger region={target_region} shard={affected_shard} "
                f"config_profile={config_profile} status=503 active_conns={misconfigured_cap} "
                'msg="connection pool saturated: active_conns hit configured cap"'
            )
        if i == 192:
            # Another decoy near-miss shard warning
            decoy3_ts = _fmt_ts(incident_dt_utc + timedelta(minutes=3, seconds=45), timezone(timedelta(hours=9)))
            log_lines.append(
                f"{decoy3_ts} WARN  service=notify-relay region=us-east-1 shard={decoy_shard_near} "
                "config_profile=prof-eta-8 status=503 active_conns=24 "
                'msg="retry queue backlog growing"'
            )
    doc_2 = "\n".join(log_lines) + "\n\n"

    # -------------------------------------------------------------------------
    # DOCUMENT 3: RUNTIME CONFIGURATION PROFILES (~19k chars, 5 tiers; only live-production is active)
    # -------------------------------------------------------------------------
    cfg_blocks = ["=== DOCUMENT 3: RUNTIME CONFIGURATION PROFILES ==="]
    profiles = [
        ("prof-alpha-1", "us-west-2", 256, 30, "stream-us-search-01"),
        ("prof-beta-3", "us-east-1", 512, 45, "stream-us-notify-02"),
        ("prof-delta-4", "ap-northeast-1", 256, 60, "stream-ap-media-04"),
        ("prof-epsilon-5", "us-west-2", 384, 30, "stream-us-edge-05"),
        ("prof-zeta-6", "us-east-1", 512, 30, "stream-us-vault-06"),
        (config_profile, target_region, baseline_cap, 15, config_stream),
        ("prof-eta-8", "eu-central-1", 256, 40, "stream-eu-metrics-08"),
        ("prof-theta-9", "ap-northeast-1", 512, 30, "stream-ap-auth-09"),
        ("prof-kappa-10", "us-west-2", 256, 35, "stream-us-session-10"),
        ("prof-lambda-11", "eu-central-1", 320, 25, "stream-eu-reconcile-11"),
    ]
    tiers = [
        ("archived-v0", "-archived-v0", False),
        ("archived-v1", "-archived-v1", False),
        ("staging-mirror", "-staging", False),
        ("live-production", "", True),
        ("scheduled-canary", "-canary-20261229", False),
    ]
    for tier_name, suffix, is_live in tiers:
        for pname, preg, base_c, tout, stream in profiles:
            actual_base = base_c if is_live else rng.choice([128, 256, 512])
            actual_stream = stream if is_live else f"{stream}-{tier_name}"
            cfg_blocks.append(
                f"profile: {pname}{suffix}\n"
                f"  snapshot_tier: {tier_name}\n"
                f"  region: {preg}\n"
                f"  config_stream: {actual_stream}\n"
                f"  baseline_max_connections: {actual_base}\n"
                f"  idle_timeout_sec: {tout}\n"
                f"  retry_backoff_ms: {rng.randint(100, 500)}\n"
                f"  tls_mode: strict_mtls\n"
                f"  notes: \"Snapshot ({tier_name}) synced by fleet-controller.\"\n"
            )
    doc_3 = "\n".join(cfg_blocks) + "\n\n"

    # -------------------------------------------------------------------------
    # DOCUMENT 4: DEPLOYMENT & REVERT CHANGELOG (~19k chars, mixed offsets, reverted & post-incident decoys)
    # -------------------------------------------------------------------------
    changes = ["=== DOCUMENT 4: DEPLOYMENT & REVERT CHANGELOG (UNORDERED BY STREAM, MIXED TIMEZONES) ==="]
    other_streams = [s for _, _, _, _, s in profiles if s != config_stream]
    rev_time_utc = datetime(2026, 12, 28, 1, 10, 0, tzinfo=timezone.utc)
    revert_action_utc = datetime(2026, 12, 28, 1, 25, 0, tzinfo=timezone.utc)
    root_cause_utc = datetime(2026, 12, 28, 2, 52, 0, tzinfo=timezone.utc)
    hotfix_utc = datetime(2026, 12, 28, 3, 42, 0, tzinfo=timezone.utc)

    for j in range(95):
        h = f"commit-{rng.randrange(0x100000, 0xffffff):06x}"
        while h in {root_cause_commit, reverted_commit, hotfix_commit}:
            h = f"commit-{rng.randrange(0x100000, 0xffffff):06x}"
        auth = rng.choice(authors)
        stream_noise = rng.choice(other_streams)
        t_noise = datetime(2026, 12, 28, 0, 5, 0, tzinfo=timezone.utc) + timedelta(minutes=j * 2)
        tz = _OFFSETS[j % len(_OFFSETS)]
        changes.append(
            f"- {_fmt_ts(t_noise, tz)} | {h} | author={auth} | stream={stream_noise} | "
            f"component={rng.choice(services)} | Refreshed TLS trust bundle and sampling window rev-{j + 10}."
        )
        if j == 22:
            # DECOY 1: Early bad commit on target config_stream that WAS REVERTED before the incident!
            changes.append(
                f"- {_fmt_ts(rev_time_utc, timezone(timedelta(hours=-5)))} | {reverted_commit} | author=m.chen | "
                f"stream={config_stream} | component=billing-ledger | "
                "Experimental pool clamp: set max_connections=6."
            )
        if j == 39:
            # REVERT of Decoy 1 before the incident!
            changes.append(
                f"- {_fmt_ts(revert_action_utc, timezone(timedelta(hours=1)))} | commit-rev901 | author=m.chen | "
                f"stream={config_stream} | component=billing-ledger | "
                f"REVERT {reverted_commit}: rolled back experimental clamp; restored max_connections={baseline_cap}."
            )
        if j == 71:
            # TRUE HOP 4 CLUE: Non-reverted commit deployed at 02:52:00Z (rendered in +09:00 -> 11:52:00+09:00)
            changes.append(
                f"- {_fmt_ts(root_cause_utc, timezone(timedelta(hours=9)))} | {root_cause_commit} | "
                f"author={commit_author} | stream={config_stream} | component=billing-ledger | "
                f"Synced staging pool override to production: set max_connections={misconfigured_cap} "
                f"(down from baseline {baseline_cap})."
            )
        if j == 86:
            # DECOY 2: Post-incident hotfix deployed AFTER incident start (03:42:00Z rendered in +01:00 -> 04:42:00+01:00)
            changes.append(
                f"- {_fmt_ts(hotfix_utc, timezone(timedelta(hours=1)))} | {hotfix_commit} | author=r.patel | "
                f"stream={config_stream} | component=billing-ledger | "
                f"Post-incident emergency mitigation: restored max_connections={baseline_cap}."
            )
    doc_4 = "\n".join(changes) + "\n\n"

    # -------------------------------------------------------------------------
    # DOCUMENT 5: ON-CALL HANDOFF NOTES (~2.2k chars)
    # -------------------------------------------------------------------------
    doc_5 = (
        "=== DOCUMENT 5: ON-CALL SRE HANDOFF NOTES ===\n"
        "- Reminder: Regional clusters log in local offset (-05:00, +01:00, +09:00, or Z). Always convert to UTC "
        "before checking whether a commit landed before or after an incident opened.\n"
        f"- Shift A initially wondered if `{decoy_shard_init}` or `{reverted_commit}` caused INC-4910, "
        "but Shift B reminded everyone to verify ticket addenda and check the changelog for REVERT entries.\n"
        "- Only `live-production` configuration profiles govern active production shards; archived, staging, "
        "and scheduled-canary profiles are non-authoritative.\n"
        "- Compute `max_connections_delta` as `misconfigured_max_connections - baseline_max_connections` "
        "(a negative integer when capacity was reduced).\n\n"
    )

    prompt = (
        "Perform a 4-hop forensic root-cause analysis of Incident `INC-4910` using STRICTLY the 5 documents below.\n"
        "Trace: (1) INC-4910's effective affected shard and UTC open timestamp, "
        "(2) that shard's region and active config profile during the incident window, "
        "(3) that live-production profile's config stream and baseline max_connections, and "
        "(4) the effective (non-reverted, pre-incident) root-cause commit on that stream, its author, "
        "the misconfigured max_connections cap, and the signed numeric delta from baseline.\n\n"
        + doc_1 + doc_2 + doc_3 + doc_4 + doc_5
        + "Return ONLY a JSON object inside a ```json block with these exact 9 keys:\n"
        "```json\n"
        "{\n"
        '  "incident_utc": "YYYY-MM-DDTHH:MM:SSZ",\n'
        '  "affected_shard": "...",\n'
        '  "region": "...",\n'
        '  "config_profile": "...",\n'
        '  "config_stream": "...",\n'
        '  "root_cause_commit": "...",\n'
        '  "commit_author": "...",\n'
        '  "misconfigured_max_connections": 0,\n'
        '  "max_connections_delta": 0\n'
        "}\n"
        "```"
    )
    expected = {
        "incident_utc": incident_utc_str,
        "affected_shard": affected_shard,
        "region": target_region,
        "config_profile": config_profile,
        "config_stream": config_stream,
        "root_cause_commit": root_cause_commit,
        "commit_author": commit_author,
        "misconfigured_max_connections": misconfigured_cap,
        "max_connections_delta": delta,
    }
    return prompt, {"expected": expected, "prompt_chars": len(prompt)}


def verify(artifact: str, context: dict[str, Any], **_: Any) -> VerificationResult:
    try:
        data = parse_object(artifact)
    except Exception as exc:
        return VerificationResult(verifier="long_context_rca", passed=False, score=0.0, summary=f"Invalid JSON: {exc}")
    return grade_fields("long_context_rca", data, context["expected"])
