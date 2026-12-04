# SPDX-License-Identifier: MIT
"""Kimi-K3's verify inside the decode graph (``ATOM_KIMI_VERIFY_IN_GRAPH``).

``VerifyHead`` is the model's ``compute_head`` (``ModelRunner._head_output``): on a speculative decode forward
in which every request verifies the full draft span, it runs the LM head, the bonus draw and the rejection
sampler's greedy or forced-acceptance verify, the same calls ``ModelRunner.postprocess`` makes eagerly, so a
decode graph's capture records them and a replay serves the step's ids and verdict (``_head_ids_serve``). The
forced-acceptance draw is seeded from the sampler's device step counter, which this head only reads; the runner
advances it when it serves the head's ids (``RejectionSampler.advance_synthetic``), so the verdict is bit-identical
to the eager verify's. Greedy rows are the eager pick too. A temperature-sampled bonus is drawn as the eager
``Sampler._independent_noise_sample`` draws it, from the same distribution (its Philox offset is the graph's).
"""

import numpy as np
import torch

from atom.model_ops.rejection_sampler import rejection_sample
from atom.utils.forward_context import get_forward_context


class VerifyHead:
    def __init__(self, compute_logits, runner) -> None:
        self.compute_logits = compute_logits
        self.runner = runner
        self.k = runner.drafter.mtp_k
        # (bs, device) -> (target rows, bonus rows, cu draft counts): the full-span layout
        # `drafter.prepare_spec_decode_indices` builds, made before the capture that reads it.
        self._indices = {}

    def indices(self, bs: int, device):
        key = (bs, device)
        if key not in self._indices:
            self._indices[key] = tuple(
                torch.as_tensor(a, dtype=torch.int32, device=device)
                for a in full_span_indices(bs, self.k)
            )
        return self._indices[key]

    def __call__(self, hidden_states: torch.Tensor):
        context = get_forward_context()
        metadata = context.attn_metadata
        rows, width = hidden_states.shape[0], self.k + 1
        if (
            context.context is None
            or context.context.is_prefill
            or getattr(metadata, "max_seqlen_q", None) != width
            or rows % width
        ):
            return None
        bs = rows // width
        runner = self.runner
        target_rows, bonus_rows, cu = self.indices(bs, hidden_states.device)
        logits = self.compute_logits(hidden_states)
        temperatures = runner.forward_vars["temperatures"].gpu[:bs]
        # rows at or below SAMPLER_EPS take the lowest-id argmax: the all-greedy pick
        bonus = runner.sampler._independent_noise_sample(
            torch.index_select(logits, 0, bonus_rows), temperatures
        )
        sampler = runner.rejection_sampler
        rates = sampler.synthetic_acceptance_rates
        return rejection_sample(
            runner.forward_vars["input_ids"].gpu[:rows],
            target_rows,
            self.k,
            cu,
            None,
            torch.index_select(logits, 0, target_rows),
            bonus,
            bonus_rows,
            synthetic_acceptance_rates=rates,
            synthetic_step=(
                None if rates is None else sampler.synthetic_step(logits.device)
            ),
        )

    def serves(self, batch) -> bool:
        """Whether this head's draw is the step's (the runner checks the rest): all greedy, or forced acceptance
        with no top-p (the eager sampled exact-match verify draws target ids this head does not).
        """
        bs = batch.total_seqs_num
        if not batch.temperatures[:bs].any():
            return True
        return (
            self.runner.rejection_sampler.synthetic_acceptance_rates is not None
            and bool((batch.top_ps[:bs] >= 1.0).all())
        )


def full_span_indices(bs: int, k: int):
    """The verify's rows when each of ``bs`` requests verifies ``k`` drafts: target rows, bonus rows, cumulative
    draft counts."""
    width = k + 1
    starts = np.arange(bs) * width
    target = (starts[:, None] + np.arange(k)).reshape(-1)
    return target, starts + k, (np.arange(bs) + 1) * k
