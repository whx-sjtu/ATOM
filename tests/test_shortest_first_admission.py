"""TTFT48 round 3: shortest-first admission and the busy decode interval.

ATOM_SCHED_SHORTEST_FIRST_AGE_S: `waiting` is ordered by the prefill tokens each
request would compute; requests that own blocks and requests older than the age
cap keep arrival order ahead of the rest. 0 (default) keeps FIFO.

ATOM_PREFILL_DECODE_INTERVAL_BUSY (+ _BUSY_QUEUE): with DP=1, the delayer arms
this shorter interval after a prefill when at least that many requests wait.
"""

import time
from unittest import mock

from conftest import MockConfig

from atom.model_engine.prefill_delayer import PrefillDelayer
from atom.model_engine.scheduler import Scheduler

BUDGET = 4096


def _sched(age_s, budget=BUDGET):
    with mock.patch(
        "atom.model_engine.scheduler.envs.ATOM_SCHED_SHORTEST_FIRST_AGE_S", age_s
    ):
        return Scheduler(
            MockConfig(
                max_num_batched_tokens=budget,
                num_kvcache_blocks=2000,
                kv_cache_block_size=4,
                max_model_len=4096,
                enable_chunked_prefill=True,
            )
        )


def _three(seq_factory):
    long_seq = seq_factory(list(range(600)))
    mid = seq_factory(list(range(1000, 1200)))
    short = seq_factory(list(range(2000, 2040)))
    now = time.time()
    for s in (long_seq, mid, short):
        s.arrive_time = now  # LLMEngine stamps it at submit
    return long_seq, mid, short


class TestShortestFirst:
    def test_off_keeps_fifo(self, seq_factory):
        sched = _sched(0.0)
        seqs = _three(seq_factory)
        for s in seqs:
            sched.add(s)
        sched._order_waiting_shortest_first()
        assert list(sched.waiting) == list(seqs)

    def test_on_orders_by_new_tokens(self, seq_factory):
        sched = _sched(60.0)
        long_seq, mid, short = _three(seq_factory)
        for s in (long_seq, mid, short):
            sched.add(s)
        sched._order_waiting_shortest_first()
        assert list(sched.waiting) == [short, mid, long_seq]

    def test_aged_requests_keep_their_place_first(self, seq_factory):
        sched = _sched(5.0)
        long_seq, mid, short = _three(seq_factory)
        for s in (long_seq, mid, short):
            sched.add(s)
        long_seq.arrive_time -= 10.0  # waited past the cap
        sched._order_waiting_shortest_first()
        assert list(sched.waiting) == [long_seq, short, mid]

    def test_unstamped_requests_are_never_passed(self, seq_factory):
        sched = _sched(5.0)
        long_seq, mid, short = _three(seq_factory)
        long_seq.arrive_time = 0.0
        for s in (long_seq, mid, short):
            sched.add(s)
        sched._order_waiting_shortest_first()
        assert list(sched.waiting) == [long_seq, short, mid]

    def test_admission_takes_the_short_one_when_budget_is_tight(self, seq_factory):
        sched = _sched(60.0, budget=256)
        long_seq, mid, short = _three(seq_factory)
        for s in (long_seq, mid, short):
            sched.add(s)
        batch, _ = sched.schedule()
        # Shortest first: 40 + 200 fit whole; the long prompt waits (FIFO would
        # have given the whole budget to its first chunk).
        assert list(batch.req_ids)[:2] == [short.id, mid.id]
        assert list(batch.num_scheduled_tokens)[:2] == [40, 200]

    def test_cached_prefix_counts_as_short(self, seq_factory):
        sched = _sched(60.0)
        sched.block_manager.can_allocate_memoized = lambda seq: (
            150 if len(seq.token_ids) == 600 else 0
        )
        long_seq, mid, short = _three(seq_factory)
        for s in (long_seq, mid, short):
            sched.add(s)
        sched._order_waiting_shortest_first()
        # 600 tokens with 150 cached blocks (600 tokens) computes 0.
        assert list(sched.waiting) == [long_seq, short, mid]


def _delayer(interval, busy, queue=2, dp_size=1):
    return PrefillDelayer(
        dp_size=dp_size,
        cpu_group=None if dp_size == 1 else object(),
        max_num_batched_tokens=16384,
        target_fill=0.05,
        stall_ticks=1,
        prefill_decode_interval=interval,
        prefill_decode_interval_busy=busy,
        busy_queue=queue,
    )


def _call(d, queued):
    return d.should_allow_prefill(
        prefillable=True,
        pending_tokens=16384,
        running_decode_batch=8,
        kv_usage=0.5,
        has_partial=False,
        oldest_waiting_age_ms=0.0,
        queued_requests=queued,
    ).allow


def _held(d, queued):
    d.notify_prefill_executed()
    n = 0
    while not _call(d, queued):
        n += 1
        assert n < 100
    return n


class TestBusyInterval:
    def test_default_keeps_one_interval(self):
        d = _delayer(12, None)
        assert _call(d, 0) is True
        assert _held(d, 5) == 12

    def test_busy_interval_when_the_queue_is_deep(self):
        d = _delayer(12, 10, queue=2)
        assert _call(d, 0) is True
        assert _held(d, 1) == 12
        assert _held(d, 2) == 10
        assert _held(d, 0) == 12

    def test_clamped_and_local_only(self):
        assert _delayer(12, 0).prefill_decode_interval_busy == 1
        assert _delayer(12, 20).prefill_decode_interval_busy == 12
        assert _delayer(0, 10).prefill_decode_interval_busy is None
        assert _delayer(12, 10, dp_size=2).prefill_decode_interval_busy is None
