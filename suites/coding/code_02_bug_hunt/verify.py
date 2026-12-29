from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

from harness.evaluators.execution import read_report, run_python
from harness.models_schema import VerificationResult

TEST_HARNESS = r'''
import asyncio, gc, json
from solution import AsyncTTLCache

class FakeClock:
    def __init__(self, t=1000.0):
        self.t = float(t)
    def __call__(self):
        return self.t
    def advance(self, dt):
        self.t += dt

async def main():
    passed = 0
    total = 0
    failures = []
    unhandled = []

    loop = asyncio.get_running_loop()
    def exc_handler(_loop, ctx):
        unhandled.append(str(ctx.get("message", "")) + ": " + repr(ctx.get("exception")))
    loop.set_exception_handler(exc_handler)

    async def run_test(name, coro):
        nonlocal passed, total
        total += 1
        try:
            await coro
            passed += 1
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")

    # 1. Stampede / single-flight coalescing (20 concurrent waiters)
    async def test_stampede():
        cache = AsyncTTLCache(max_size=10, default_ttl=5.0)
        calls = 0
        async def loader():
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.04)
            return "computed_val"
        res = await asyncio.gather(*[cache.get_or_compute("k1", loader) for _ in range(20)])
        assert res == ["computed_val"] * 20, f"Unexpected results: {res}"
        assert calls == 1, f"Stampede! loader called {calls} times instead of 1"

    # 2. Cancellation safety (partial): Waiter #1 cancels, Waiter #2 & #3 STILL succeed!
    async def test_cancel_partial():
        cache = AsyncTTLCache(max_size=10, default_ttl=5.0)
        started = asyncio.Event()
        gate = asyncio.Event()
        calls = 0
        async def loader():
            nonlocal calls
            calls += 1
            started.set()
            await gate.wait()
            return "survived"

        t1 = asyncio.create_task(cache.get_or_compute("shared", loader))
        await started.wait()
        t2 = asyncio.create_task(cache.get_or_compute("shared", loader))
        t3 = asyncio.create_task(cache.get_or_compute("shared", loader))
        await asyncio.sleep(0.01)

        t1.cancel()
        try:
            await t1
            raise AssertionError("t1 should have raised CancelledError")
        except asyncio.CancelledError:
            pass

        gate.set()
        r2, r3 = await asyncio.gather(t2, t3)
        assert (r2, r3) == ("survived", "survived"), f"Waiters got {(r2, r3)}"
        assert calls == 1, f"Loader called {calls} times instead of 1"
        assert cache.get("shared") == "survived"

    # 3. Cancellation safety (all cancel): underlying loader MUST be cancelled & next call retries
    async def test_cancel_all():
        cache = AsyncTTLCache(max_size=10, default_ttl=5.0)
        started = asyncio.Event()
        loader_cancelled = asyncio.Event()
        calls = 0
        async def loader():
            nonlocal calls
            calls += 1
            if calls == 1:
                started.set()
                try:
                    await asyncio.sleep(10.0)
                except asyncio.CancelledError:
                    loader_cancelled.set()
                    raise
            return "after_cancel"

        t1 = asyncio.create_task(cache.get_or_compute("only", loader))
        await started.wait()
        t2 = asyncio.create_task(cache.get_or_compute("only", loader))
        await asyncio.sleep(0.01)
        t1.cancel()
        t2.cancel()
        for t in (t1, t2):
            try:
                await t
            except asyncio.CancelledError:
                pass
        await asyncio.wait_for(loader_cancelled.wait(), timeout=0.5)
        res = await cache.get_or_compute("only", loader)
        assert res == "after_cancel" and calls == 2, f"Expected retry success, got {res}, calls={calls}"

    # 4. Stale-while-revalidate: immediate stale return + background refresh
    async def test_swr_basic():
        clk = FakeClock(100.0)
        cache = AsyncTTLCache(max_size=10, default_ttl=10.0, clock=clk)
        cache.set("k", "v1", ttl=10.0, stale_ttl=20.0)
        clk.advance(15.0)  # now=115: stale (110 <= 115 < 130)
        assert cache.get("k", "MISS") == "MISS", "get() must not return stale value"

        refresh_started = asyncio.Event()
        refresh_gate = asyncio.Event()
        calls = 0
        async def loader():
            nonlocal calls
            calls += 1
            refresh_started.set()
            await refresh_gate.wait()
            return "v2"

        got = await cache.get_or_compute("k", loader, ttl=10.0, stale_ttl=20.0, stale_while_revalidate=True)
        assert got == "v1", f"SWR should return stale v1 immediately, got {got}"
        await asyncio.wait_for(refresh_started.wait(), timeout=0.5)
        # Second SWR call while refresh in-flight must NOT start a second loader
        got2 = await cache.get_or_compute("k", loader, ttl=10.0, stale_ttl=20.0, stale_while_revalidate=True)
        assert got2 == "v1" and calls == 1, f"Duplicate SWR refresh spawned (calls={calls})"

        refresh_gate.set()
        await asyncio.sleep(0.02)
        assert cache.get("k") == "v2", f"Background SWR refresh did not populate v2: {cache.get('k')}"

    # 5. SWR background failure must not poison cache or leak unhandled task exceptions
    async def test_swr_bg_error():
        clk = FakeClock(100.0)
        cache = AsyncTTLCache(max_size=10, default_ttl=10.0, clock=clk)
        cache.set("k", "old", ttl=10.0, stale_ttl=20.0)
        clk.advance(15.0)

        calls = 0
        async def flaky():
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.01)
            if calls == 1:
                raise RuntimeError("bg boom")
            return "fresh_ok"

        v = await cache.get_or_compute("k", flaky, ttl=10.0, stale_ttl=20.0, stale_while_revalidate=True)
        assert v == "old"
        await asyncio.sleep(0.04)
        gc.collect()
        # Now advance past stale window and verify clean recovery
        clk.advance(20.0)
        v2 = await cache.get_or_compute("k", flaky, ttl=10.0, stale_ttl=20.0, stale_while_revalidate=True)
        assert v2 == "fresh_ok" and calls == 2

    # 6. SWR foreground coalescing + cancellation of foreground waiter does NOT kill bg SWR refresh
    async def test_swr_fg_coalesce_and_cancel():
        clk = FakeClock(100.0)
        cache = AsyncTTLCache(max_size=10, default_ttl=10.0, clock=clk)
        cache.set("k", "stale_v", ttl=10.0, stale_ttl=20.0)
        clk.advance(15.0)

        started = asyncio.Event()
        gate = asyncio.Event()
        calls = 0
        async def loader():
            nonlocal calls
            calls += 1
            started.set()
            await gate.wait()
            return "refreshed_v"

        # Trigger background refresh via SWR
        v_stale = await cache.get_or_compute("k", loader, ttl=10.0, stale_ttl=20.0, stale_while_revalidate=True)
        assert v_stale == "stale_v"
        await asyncio.wait_for(started.wait(), timeout=0.5)

        # Foreground caller (stale_while_revalidate=False) joins the in-flight bg refresh
        fg_task = asyncio.create_task(cache.get_or_compute("k", loader, ttl=10.0, stale_while_revalidate=False))
        await asyncio.sleep(0.01)
        assert calls == 1, f"Foreground caller did not coalesce with bg SWR refresh (calls={calls})"

        # Cancel foreground caller -> bg refresh MUST still complete!
        fg_task.cancel()
        try:
            await fg_task
        except asyncio.CancelledError:
            pass

        gate.set()
        await asyncio.sleep(0.02)
        assert cache.get("k") == "refreshed_v", "Cancelling fg waiter killed background SWR refresh!"

    # 7. Past stale_until: SWR must block and load fresh value
    async def test_swr_past_stale_window():
        clk = FakeClock(100.0)
        cache = AsyncTTLCache(max_size=10, default_ttl=10.0, clock=clk)
        cache.set("k", "ancient", ttl=10.0, stale_ttl=5.0)
        clk.advance(15.0)  # now == stale_until (dead)
        async def loader():
            await asyncio.sleep(0.01)
            return "brand_new"
        v = await cache.get_or_compute("k", loader, ttl=10.0, stale_ttl=5.0, stale_while_revalidate=True)
        assert v == "brand_new", f"Dead entry served stale: {v}"

    # 8. Exception propagation + non-poisoning retry
    async def test_error_recovery():
        cache = AsyncTTLCache(max_size=10, default_ttl=5.0)
        attempts = 0
        async def flaky():
            nonlocal attempts
            attempts += 1
            await asyncio.sleep(0.02)
            if attempts == 1:
                raise ValueError("transient_db_err")
            return "recovered"
        res = await asyncio.gather(
            cache.get_or_compute("bad", flaky),
            cache.get_or_compute("bad", flaky),
            cache.get_or_compute("bad", flaky),
            return_exceptions=True,
        )
        assert all(isinstance(r, ValueError) for r in res), f"Expected ValueError for all, got {res}"
        assert attempts == 1, f"Failed loader was not coalesced (attempts={attempts})"
        assert await cache.get_or_compute("bad", flaky) == "recovered"
        assert attempts == 2

    # 9. Falsy values AND None must be treated as valid cache hits
    async def test_falsy_and_none():
        cache = AsyncTTLCache(max_size=10, default_ttl=60.0)
        sentinel = object()
        for idx, val in enumerate([None, 0, False, "", []]):
            calls = 0
            async def make(v=val):
                nonlocal calls
                calls += 1
                return v
            key = f"falsy_{idx}"
            v1 = await cache.get_or_compute(key, make)
            v2 = await cache.get_or_compute(key, make)
            assert v1 == val and v2 == val and type(v1) is type(val), f"Wrong value for {key}: {v1}, {v2}"
            assert calls == 1, f"Value {val!r} caused recompute (calls={calls})"
            g = cache.get(key, sentinel)
            assert g is not sentinel and g == val and type(g) is type(val), f"get() missed {val!r}"

    # 10. True LRU eviction & purging dead entries before evicting live entries
    async def test_lru_and_purge():
        clk = FakeClock(0.0)
        cache = AsyncTTLCache(max_size=2, default_ttl=10.0, clock=clk)
        cache.set("a", 1, ttl=5.0)
        cache.set("b", 2, ttl=20.0)
        clk.advance(6.0)  # 'a' is now dead; 'b' is live
        cache.set("c", 3, ttl=20.0)  # should purge dead 'a', NOT evict live 'b'!
        assert cache.get("b") == 2 and cache.get("c") == 3
        assert len(cache) == 2
        # Refresh 'b' via get(), then insert 'd' -> 'c' is LRU and must be evicted
        assert cache.get("b") == 2
        cache.set("d", 4, ttl=20.0)
        assert cache.get("b") == 2 and cache.get("d") == 4 and cache.get("c") is None

    # 11. Injectable clock & zero/negative TTL + len()
    async def test_clock_and_zero_ttl():
        clk = FakeClock(50.0)
        cache = AsyncTTLCache(max_size=5, default_ttl=10.0, clock=clk)
        cache.set("x", 42)
        assert cache.get("x") == 42 and len(cache) == 1
        clk.advance(9.99)
        assert cache.get("x") == 42
        clk.advance(0.02)
        assert cache.get("x") is None and len(cache) == 0
        cache.set("z0", 1, ttl=0)
        cache.set("zneg", 2, ttl=-5)
        assert cache.get("z0") is None and cache.get("zneg") is None and len(cache) == 0

    # 12. Independent keys run concurrently
    async def test_parallel_keys():
        cache = AsyncTTLCache(max_size=10, default_ttl=5.0)
        async def slow(v):
            await asyncio.sleep(0.08)
            return v
        t0 = asyncio.get_running_loop().time()
        a, b, c = await asyncio.gather(
            cache.get_or_compute("kA", lambda: slow("A")),
            cache.get_or_compute("kB", lambda: slow("B")),
            cache.get_or_compute("kC", lambda: slow("C")),
        )
        dt = asyncio.get_running_loop().time() - t0
        assert (a, b, c) == ("A", "B", "C")
        assert dt < 0.20, f"Independent keys serialized ({dt:.2f}s)"

    for name, coro in [
        ("stampede_single_flight", test_stampede()),
        ("cancel_partial_safety", test_cancel_partial()),
        ("cancel_all_cleanup", test_cancel_all()),
        ("swr_basic_and_single_flight", test_swr_basic()),
        ("swr_bg_error_non_poisoning", test_swr_bg_error()),
        ("swr_fg_coalesce_and_cancel", test_swr_fg_coalesce_and_cancel()),
        ("swr_past_stale_window", test_swr_past_stale_window()),
        ("error_propagation_recovery", test_error_recovery()),
        ("falsy_and_none_hits", test_falsy_and_none()),
        ("lru_and_dead_purge", test_lru_and_purge()),
        ("clock_and_zero_ttl", test_clock_and_zero_ttl()),
        ("parallel_distinct_keys", test_parallel_keys()),
    ]:
        await run_test(name, coro)

    # Ensure zero unhandled background task exceptions leaked
    await asyncio.sleep(0.02)
    gc.collect()
    total += 1
    if not unhandled:
        passed += 1
    else:
        failures.append(f"unhandled_task_exceptions: {unhandled[:3]}")

    print(json.dumps({"passed": passed, "total": total, "failures": failures[:8]}))

asyncio.run(main())
'''


def verify(artifact: str, **_: Any) -> VerificationResult:
    if not artifact.strip():
        return VerificationResult(verifier="async_cache_tests", passed=False, score=0.0, summary="No Python code extracted")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "solution.py").write_text(artifact, encoding="utf-8")
        (tmp_path / "run_tests.py").write_text(TEST_HARNESS, encoding="utf-8")
        try:
            proc = run_python(["run_tests.py"], cwd=tmp_path, timeout=15)
        except subprocess.TimeoutExpired:
            return VerificationResult(verifier="async_cache_tests", passed=False, score=0.0, summary="Timed out (likely deadlock)")

        if proc.returncode != 0 or not proc.stdout.strip():
            err = (proc.stderr or proc.stdout).strip()[:400]
            return VerificationResult(verifier="async_cache_tests", passed=False, score=0.0, summary=f"Runtime error: {err}")

        data = read_report(proc.stdout, 13)
        p, t = data["passed"], data["total"]
        return VerificationResult(
            verifier="async_cache_tests",
            passed=p == t,
            score=round(p / max(t, 1), 3),
            summary=f"Passed {p}/{t} async concurrency, cancellation, SWR & LRU torture tests",
            details=data,
        )
