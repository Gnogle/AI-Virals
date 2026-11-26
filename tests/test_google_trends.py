from collections import deque

import pytest

from clipfinder.trends.google_trends import (
    GoogleTrendsProvider,
    build_google_batches,
    map_google_timeframe,
    score_google_series,
)


def test_google_batches_reserve_anchor_slot_and_dedupe_terms() -> None:
    batches = build_google_batches(["alpha", "beta", "ALPHA", "gamma", "delta", "epsilon"], "anchor")

    assert batches == [["anchor", "alpha", "beta", "gamma", "delta"], ["anchor", "epsilon"]]


@pytest.mark.parametrize(
    ("timeframe", "expected"),
    [("24h", "now 1-d"), ("7d", "now 7-d"), ("30d", "today 1-m"), ("90d", "today 3-m")],
)
def test_google_timeframe_mapping(timeframe: str, expected: str) -> None:
    assert map_google_timeframe(timeframe) == expected


def test_google_timeframe_rejects_unsupported_values() -> None:
    with pytest.raises(ValueError, match="24h, 7d, 30d, or 90d"):
        map_google_timeframe("3h")


@pytest.mark.parametrize(
    ("values", "expected"),
    [([0, 0, 0, 0], 0), ([10, 10, 10, 10], 6), ([10, 10, 30, 30], 58), ([40, 40, 20, 20], 12), ([0, 0, 100, 100], 100)],
)
def test_google_value_formula_boundaries(values: list[float], expected: float) -> None:
    score, details = score_google_series(values)

    assert score == expected
    assert details["all_zero"] is (not any(values))


def test_google_anchor_rescaling_makes_batches_comparable() -> None:
    frames = deque([
        {
            "YouTube": [10, 10, 10, 10], "alpha": [10, 10, 20, 20],
            "beta": [10, 10, 20, 20], "gamma": [10, 10, 20, 20], "delta": [10, 10, 20, 20],
            "isPartial": [False, False, False, False],
        },
        {
            "YouTube": [20, 20, 20, 20], "epsilon": [20, 20, 40, 40],
            "isPartial": [False, False, False, False],
        },
    ])

    class FakeClient:
        def __init__(self) -> None:
            self.batches = []

        def build_payload(self, batch, **_kwargs) -> None:
            self.batches.append(batch)

        def interest_over_time(self):
            return frames.popleft()

    client = FakeClient()
    provider = GoogleTrendsProvider(anchor_term="YouTube", client=client, sleep=lambda _delay: None)

    signals = provider.lookup(["alpha", "beta", "gamma", "delta", "epsilon"], "US", "en", "7d")

    assert client.batches == [
        ["YouTube", "alpha", "beta", "gamma", "delta"], ["YouTube", "epsilon"],
    ]
    assert signals[0].value_0_100 == signals[-1].value_0_100
    assert signals[-1].raw["anchor_rescale_ratio"] == 0.5
    assert signals[-1].raw["anchor_term"] == "YouTube"
    assert signals[-1].raw["raw_values"] == [20, 20, 40, 40]


def test_google_drops_partial_point_and_marks_all_zero_data() -> None:
    class FakeClient:
        def build_payload(self, *_args, **_kwargs) -> None:
            pass

        def interest_over_time(self):
            return {
                "anchor": [0, 0, 0], "zero term": [0, 0, 100],
                "isPartial": [False, False, True],
            }

    provider = GoogleTrendsProvider(anchor_term="anchor", client=FakeClient())
    signal = provider.lookup(["zero term"], "US", "en", "7d")[0]

    assert signal.ok
    assert signal.value_0_100 == 0
    assert signal.raw["all_zero"] is True
    assert signal.raw["partial_points_omitted"] == 1


def test_google_block_stops_batches_and_emits_one_clear_warning() -> None:
    class FakeClient:
        def build_payload(self, *_args, **_kwargs) -> None:
            pass

        def interest_over_time(self):
            raise RuntimeError("Google captcha unusual traffic")

    provider = GoogleTrendsProvider(anchor_term="anchor", client=FakeClient())

    signals = provider.lookup(["one", "two", "three", "four", "five"], "US", "en", "7d")

    assert provider.requests_made == 2
    assert len(provider.warnings) == 1
    assert "blocked by Google, try again later" in provider.warnings[0]
    assert all(not signal.ok and signal.error == "google_blocked" for signal in signals)


def test_google_retries_429_with_backoff() -> None:
    class RateLimitedError(Exception):
        response = type("Response", (), {"status_code": 429})()

    class FakeClient:
        attempts = 0

        def build_payload(self, *_args, **_kwargs) -> None:
            pass

        def interest_over_time(self):
            self.attempts += 1
            if self.attempts == 1:
                raise RateLimitedError("429")
            return {
                "anchor": [10, 10, 10, 10], "topic": [5, 5, 10, 10],
                "isPartial": [False] * 4,
            }

    delays = []
    clock = [0.0]

    def sleep(delay: float) -> None:
        delays.append(delay)
        clock[0] += delay

    client = FakeClient()
    provider = GoogleTrendsProvider(
        client=client, sleep=sleep, monotonic=lambda: clock[0],
    )

    result = provider.lookup(["topic"], "US", "en", "7d")

    assert result[0].ok
    assert client.attempts == 2
    assert provider.requests_made == 4
    assert delays == [2.0, 1.0, 1.0, 2.0]


def test_google_request_cap_counts_token_and_data_calls() -> None:
    class FakeClient:
        def build_payload(self, *_args, **_kwargs) -> None:
            pass

        def interest_over_time(self):
            return {}

    provider = GoogleTrendsProvider(
        anchor_term="anchor", client=FakeClient(), max_requests_per_run=1,
        sleep=lambda _delay: None,
    )

    signals = provider.lookup(["topic"], "US", "en", "7d")

    assert provider.requests_made == 1
    assert signals[0].error == "request_cap_exceeded"
    assert provider.skipped_terms == ["topic"]


def test_google_meter_includes_pytrends_constructor_cookie_request(monkeypatch) -> None:
    import sys
    from types import ModuleType, SimpleNamespace

    class FakeTrendReq:
        def __init__(self, **kwargs) -> None:
            self.hl = kwargs["hl"]
            self.timeout = kwargs["timeout"]
            self.requests_args = {}
            self.proxies = []
            self.proxy_index = 0
            self.GetGoogleCookie()

        def GetGoogleCookie(self):
            return None

        def build_payload(self, *_args, **_kwargs) -> None:
            self._get_data()

        def interest_over_time(self):
            self._get_data()
            return {}

        def _get_data(self):
            return None

    package = ModuleType("pytrends")
    request_module = ModuleType("pytrends.request")
    request_module.TrendReq = FakeTrendReq
    request_module.BASE_TRENDS_URL = "https://trends.example"
    request_module.requests = SimpleNamespace(
        get=lambda *_args, **_kwargs: SimpleNamespace(cookies={}),
    )
    package.request = request_module
    monkeypatch.setitem(sys.modules, "pytrends", package)
    monkeypatch.setitem(sys.modules, "pytrends.request", request_module)
    clock = [0.0]

    def sleep(delay: float) -> None:
        clock[0] += delay

    provider = GoogleTrendsProvider(
        anchor_term="anchor", max_requests_per_run=2,
        sleep=sleep, monotonic=lambda: clock[0],
    )

    signal = provider.lookup(["topic"], "US", "en", "7d")[0]

    assert provider.requests_made == 2
    assert signal.error == "request_cap_exceeded"


def test_google_missing_pytrends_has_actionable_install_error(monkeypatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "pytrends", None)
    provider = GoogleTrendsProvider()

    signal = provider.lookup(["topic"], "US", "en", "7d")[0]

    assert signal.error == "missing_optional_dependency"
    assert "pip install 'clip-finder[google-trends]'" in provider.warnings[0]