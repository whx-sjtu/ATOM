"""A running chunked prefill and the requests waiting behind it.

ATOM_SCHED_PARTIAL_RESERVE_TOKENS: Phase 1 sizes the partials' chunks as if the
reserve were already batched, so Phase 2 admits waiting requests beside a long
prefill instead of queueing them until its last chunk. The reserve is what the
head of `waiting` would compute, capped; 0 (default) changes nothing.

ATOM_PREFILL_DECODE_INTERVAL_PARTIAL: after a prefill that leaves a chunked
prefill in progress, the delayer arms this (shorter) decode interval instead of
ATOM_PREFILL_DECODE_INTERVAL; unset (default) keeps one interval.

ATOM_PREFILL_PARTIAL_CONTINUE / _INTERVAL N: after such a prefill the delayer
arms N decode passes and then fires the next chunk without coalescing; every
other row of the decision table is unchanged.
"""

from unittest import mock

from conftest import MockConfig

from atom.model_engine.prefill_delayer import PrefillDelayer
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler

BUDGET = 256  # partial chunks are floored onto a 64-token grid


def _empty_output():
    return ScheduledBatchOutput(
        req_ids=[],
        token_ids=[],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )


def _sched(reserve):
    with mock.patch(
        "atom.model_engine.scheduler.envs.ATOM_SCHED_PARTIAL_RESERVE_TOKENS", reserve
    ):
        return Scheduler(
            MockConfig(
                max_num_batched_tokens=BUDGET,
                num_kvcache_blocks=800,
                kv_cache_block_size=4,
                max_model_len=2048,
                enable_chunked_prefill=True,
            )
        )


def _long_then_short(sched, seq_factory, short_len=64):
    """A 900-token prompt takes the first step alone; a short one arrives."""
    long_seq = seq_factory(list(range(900)))
    sched.add(long_seq)
    batch1, _ = sched.schedule()
    assert list(batch1.num_scheduled_tokens) == [BUDGET]
    sched.postprocess(list(sched.running), _empty_output(), batch=batch1)
    assert long_seq.is_partial_prefill
    short = seq_factory(list(range(5000, 5000 + short_len)))
    sched.add(short)
    batch2, _ = sched.schedule()
    return long_seq, short, batch2


class TestPartialReserve:
    def test_off_short_request_waits_for_the_long_prefill(self, seq_factory):
        sched = _sched(0)
        long_seq, short, batch2 = _long_then_short(sched, seq_factory)
        assert list(batch2.req_ids) == [long_seq.id]
        assert list(batch2.num_scheduled_tokens) == [BUDGET]
        assert short in sched.waiting

    def test_on_short_request_rides_beside_the_long_prefill(self, seq_factory):
        sched = _sched(128)
        long_seq, short, batch2 = _long_then_short(sched, seq_factory)
        # The head needs 64: the partial leaves them, the short prompt is
        # admitted whole in the same step.
        assert list(batch2.req_ids) == [long_seq.id, short.id]
        assert list(batch2.num_scheduled_tokens) == [192, 64]
        assert batch2.total_tokens_num_prefill == BUDGET
        assert short not in sched.waiting

    def test_reserve_capped_for_a_long_head(self, seq_factory):
        sched = _sched(64)
        long_seq, short, batch2 = _long_then_short(sched, seq_factory, short_len=150)
        # The head would compute 150; the cap bounds what the partial leaves.
        assert list(batch2.req_ids) == [long_seq.id, short.id]
        assert list(batch2.num_scheduled_tokens) == [192, 64]

    def test_no_reserve_without_waiting_requests(self, seq_factory):
        sched = _sched(128)
        long_seq = seq_factory(list(range(900)))
        sched.add(long_seq)
        batch1, _ = sched.schedule()
        sched.postprocess(list(sched.running), _empty_output(), batch=batch1)
        batch2, _ = sched.schedule()
        assert list(batch2.num_scheduled_tokens) == [BUDGET]

    def test_no_reserve_when_no_slot_is_free(self, seq_factory):
        sched = _sched(128)
        sched.max_num_seqs = 1
        long_seq, short, batch2 = _long_then_short(sched, seq_factory)
        assert list(batch2.req_ids) == [long_seq.id]
        assert list(batch2.num_scheduled_tokens) == [BUDGET]
        assert short in sched.waiting

    def test_partials_keep_one_aligned_unit(self, seq_factory):
        sched = _sched(BUDGET)
        long_seq, short, batch2 = _long_then_short(sched, seq_factory, short_len=250)
        # A reserve that would leave the partial less than one 64-token unit
        # is not taken: the long prefill must not starve.
        assert list(batch2.req_ids) == [long_seq.id]
        assert list(batch2.num_scheduled_tokens) == [BUDGET]
        assert short in sched.waiting


def _delayer(interval, partial_interval):
    return PrefillDelayer(
        dp_size=1,
        cpu_group=None,
        max_num_batched_tokens=16384,
        target_fill=0.05,
        stall_ticks=1,
        prefill_decode_interval=interval,
        prefill_decode_interval_partial=partial_interval,
    )


def _call(d, has_partial):
    return d.should_allow_prefill(
        prefillable=True,
        pending_tokens=16384,
        running_decode_batch=8,
        kv_usage=0.5,
        has_partial=has_partial,
        oldest_waiting_age_ms=0.0,
    ).allow


def _held_passes(d, has_partial):
    d.notify_prefill_executed()
    n = 0
    while not _call(d, has_partial):
        n += 1
        assert n < 100
    return n


class TestPartialInterval:
    def test_default_keeps_one_interval(self):
        d = _delayer(8, None)
        assert d.prefill_decode_interval_partial is None
        assert _call(d, False) is True  # first call seeds
        assert _held_passes(d, True) == 8
        assert _held_passes(d, False) == 8

    def test_shorter_interval_while_a_chunked_prefill_runs(self):
        d = _delayer(8, 4)
        assert _call(d, False) is True
        assert _held_passes(d, True) == 4
        assert _held_passes(d, False) == 8
        assert _held_passes(d, True) == 4

    def test_clamped_to_one_and_to_the_interval(self):
        assert _delayer(8, 0).prefill_decode_interval_partial == 1
        assert _delayer(8, 20).prefill_decode_interval_partial == 8
        # Without an interval there is nothing to shorten.
        assert _delayer(0, 4).prefill_decode_interval_partial is None


INTERVAL = 24
TAIL = 7232  # a 40k prompt's last chunk: fill 0.44, below the 0.9 target


def _continue_delayer(partial_continue=2, busy=None, partial=None, interval=INTERVAL):
    # Production coalescer defaults (target fill 0.9, partial bound 100): only
    # the decode interval and the new row can release the tail chunk early.
    return PrefillDelayer(
        dp_size=1,
        cpu_group=None,
        max_num_batched_tokens=16384,
        stall_ticks=1000,
        prefill_decode_interval=interval,
        prefill_decode_interval_partial=partial,
        partial_continue=partial_continue,
        prefill_decode_interval_busy=busy,
    )


def _tick(d, has_partial, queued=0):
    return d.should_allow_prefill(
        prefillable=True,
        pending_tokens=TAIL,
        running_decode_batch=30,
        kv_usage=0.5,
        has_partial=has_partial,
        queued_requests=queued,
    ).allow


def _held_after_prefill(d, has_partial, queued=0, limit=200):
    """Decisions held after a prefill forward until the next FIRE (None if
    none within `limit`)."""
    d.notify_prefill_executed()
    for n in range(limit):
        if _tick(d, has_partial, queued):
            return n
    return None


class TestPartialContinue:
    def test_off_partial_waits_interval_then_coalescer(self):
        d = _continue_delayer(partial_continue=None)
        assert d.partial_continue is False
        assert _tick(d, False) is True  # first call seeds
        # 24 protected passes, then the partial bound (100 coalescer ticks)
        assert _held_after_prefill(d, True) == INTERVAL + 100
        assert d._stat_hold_decode_interval == INTERVAL

    def test_partial_fires_after_n_decode_passes(self):
        d = _continue_delayer()
        assert d.partial_continue is True
        assert _tick(d, False) is True
        assert _held_after_prefill(d, True) == 2
        assert d._stat_hold_decode_interval == 2
        assert d._stat_fire_partial == 1
        # and again for the chunk after it
        assert _held_after_prefill(d, True) == 2

    def test_whole_prefill_keeps_interval_and_coalescer(self):
        d = _continue_delayer()
        assert _tick(d, False) is True
        # No partial left: the full interval, then the fill target holds the
        # (non-partial) waiting work as before.
        assert _held_after_prefill(d, False, limit=INTERVAL + 5) is None
        assert d._stat_hold_decode_interval == INTERVAL
        assert d._stat_fire_partial == 0

    def test_shorter_busy_interval_still_wins(self):
        d = _continue_delayer(busy=1)
        assert _tick(d, False) is True
        assert _held_after_prefill(d, True, queued=2) == 1

    def test_replaces_the_partial_interval(self):
        assert _continue_delayer(partial=8).prefill_decode_interval_partial == 2
        assert (
            _continue_delayer(partial=8, partial_continue=None).partial_continue
            is False
        )

    def test_clamped_and_needs_an_interval(self):
        assert (
            _continue_delayer(partial_continue=0).prefill_decode_interval_partial == 1
        )
        assert (
            _continue_delayer(partial_continue=50).prefill_decode_interval_partial == 24
        )
        d = _continue_delayer(interval=0)
        assert d.partial_continue is False
        assert d.prefill_decode_interval_partial is None

    def test_env_defaults(self, monkeypatch):
        from atom.utils import envs

        monkeypatch.delenv("ATOM_PREFILL_PARTIAL_CONTINUE", raising=False)
        monkeypatch.delenv("ATOM_PREFILL_PARTIAL_INTERVAL", raising=False)
        assert envs.ATOM_PREFILL_PARTIAL_CONTINUE is False
        assert envs.ATOM_PREFILL_PARTIAL_INTERVAL == 2
        monkeypatch.setenv("ATOM_PREFILL_PARTIAL_CONTINUE", "1")
        monkeypatch.setenv("ATOM_PREFILL_PARTIAL_INTERVAL", "3")
        assert envs.ATOM_PREFILL_PARTIAL_CONTINUE is True
        assert envs.ATOM_PREFILL_PARTIAL_INTERVAL == 3
