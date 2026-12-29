from __future__ import annotations

import re
from typing import Any

from harness.evaluators.structured import parse_object
from harness.models_schema import VerificationResult

EXPECTED_COUNTS = [7, 9, 11, 13, 15, 17, 19, 21]
ACROSTIC = "CHIMNEYS"
FORBIDDEN_LETTER = "u"
FORBIDDEN_BIGRAM = "th"
REQUIRED_ENDING = "glow."
_WORD_RE = re.compile(r"^[A-Za-z]+[,;:]?$")


def verify(artifact: str, **_: Any) -> VerificationResult:
    try:
        data = parse_object(artifact)
        if set(data.keys()) != {"sentences"}:
            raise ValueError(f"Expected only key 'sentences', got {sorted(data.keys())}")
        sents = data["sentences"]
        if not isinstance(sents, list) or not all(isinstance(s, str) for s in sents):
            raise ValueError("Expected 'sentences' to be a list of strings")
    except Exception as exc:
        return VerificationResult(
            verifier="constraint_gauntlet",
            passed=False,
            score=0.0,
            summary=f"Invalid JSON: {exc}",
        )

    count_ok = len(sents) == len(EXPECTED_COUNTS)
    unique_sentences_ok = len({s.strip().lower() for s in sents}) == len(sents) and count_ok
    per_sentence: list[dict[str, Any]] = []
    checks_passed = int(count_ok) + int(unique_sentences_ok)
    # 2 global checks + 6 per-sentence checks (word_count+format, acrostic, ending, no_u, no_th, lexical_diversity)
    total_checks = 2 + len(EXPECTED_COUNTS) * 6

    for idx, (exp_wc, exp_letter) in enumerate(zip(EXPECTED_COUNTS, ACROSTIC)):
        if idx >= len(sents):
            per_sentence.append({"idx": idx + 1, "missing": True})
            continue
        s = sents[idx].strip()
        low = s.lower()
        words = s.split()
        wc = len(words)

        # Every non-final token must be a plain alphabetic word (optional trailing , ; :) and final token must be 'glow.'
        no_forbidden_punct = not any(ch in s for ch in "-/—–0123456789")
        body_words_valid = bool(words) and all(_WORD_RE.fullmatch(w) for w in words[:-1])
        wc_ok = wc == exp_wc and no_forbidden_punct and body_words_valid

        first_alpha = next((c for c in s if c.isalpha()), "")
        acrostic_ok = first_alpha.upper() == exp_letter

        ends_ok = bool(words) and words[-1] == REQUIRED_ENDING and not any(c in s[:-1] for c in ".!?")
        no_u = bool(s) and FORBIDDEN_LETTER not in low
        no_th = bool(s) and FORBIDDEN_BIGRAM not in low

        norm_words = [re.sub(r"[^a-z]", "", w.lower()) for w in words]
        unique_ratio = (len(set(norm_words)) / len(norm_words)) if norm_words else 0.0
        diversity_ok = unique_ratio >= 0.65

        checks_passed += (
            int(wc_ok)
            + int(acrostic_ok)
            + int(ends_ok)
            + int(no_u)
            + int(no_th)
            + int(diversity_ok)
        )
        per_sentence.append(
            {
                "idx": idx + 1,
                "word_count": wc,
                "expected_words": exp_wc,
                "wc_ok": wc_ok,
                "expected_initial": exp_letter,
                "actual_initial": first_alpha.upper(),
                "acrostic_ok": acrostic_ok,
                "ends_ok": ends_ok,
                "no_u": no_u,
                "no_th": no_th,
                "unique_word_ratio": round(unique_ratio, 3),
                "diversity_ok": diversity_ok,
            }
        )

    score = round(checks_passed / total_checks, 3)
    passed = checks_passed == total_checks
    return VerificationResult(
        verifier="constraint_gauntlet",
        passed=passed,
        score=score,
        summary=f"Constraint checks passed: {checks_passed}/{total_checks}",
        details={
            "sentence_count": len(sents),
            "unique_sentences_ok": unique_sentences_ok,
            "per_sentence": per_sentence,
        },
    )
