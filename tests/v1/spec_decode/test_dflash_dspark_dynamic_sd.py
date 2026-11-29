# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Dynamic SD draft-step capping in DFlash and DSpark speculators."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

pytestmark = pytest.mark.cpu_test


def _make_dflash_stub(
    *,
    max_num_reqs: int = 32,
    n_spec: int = 7,
    dp_size: int = 1,
    schedule: list[tuple[int, int, int]] | None = None,
    captured_reqs: list[int] | None = None,
) -> DFlashSpeculator:
    spec = DFlashSpeculator.__new__(DFlashSpeculator)
    spec.max_num_reqs = max_num_reqs
    spec.num_speculative_steps = n_spec
    spec.num_query_per_req = n_spec
    spec.dp_size = dp_size
    spec.dynamic_sd_lookup = (
        build_dynamic_sd_schedule_lookup(
            schedule,
            vllm_max_batch_size=max_num_reqs,
            vllm_num_speculative_tokens=n_spec,
        )
        if schedule is not None
        else None
    )
    if captured_reqs is not None:
        mgr = MagicMock()
        mgr._capture_descs = {
            CUDAGraphMode.FULL: [
                SimpleNamespace(num_reqs=n, num_tokens=n * n_spec)
                for n in reversed(captured_reqs)
            ]
        }
        spec.query_cudagraph_manager = mgr
    else:
        spec.query_cudagraph_manager = None
    spec._graph_draft_steps = {}
    return spec


def test_compute_graph_draft_steps_aligned_and_straddling_buckets():
    # Aligned schedule: graph 8 covers 5..8 (K=5), graph 12 covers 9..12 (K=3).
    spec = _make_dflash_stub(
        schedule=[(1, 8, 5), (9, 32, 3)],
        captured_reqs=[1, 2, 4, 8, 12, 16, 24, 32],
    )
    assert spec._compute_graph_draft_steps() == {
        1: 5,
        2: 5,
        4: 5,
        8: 5,
        12: 3,
        16: 3,
        24: 3,
        32: 3,
    }

    # Straddling schedule: graph 12 covers 9..12 where 9..10 need K=5 and 11..12
    # need K=3, so graph 12 must safely draft max(5, 5, 3, 3) = 5.
    straddle = _make_dflash_stub(
        schedule=[(1, 10, 5), (11, 32, 3)],
        captured_reqs=[1, 4, 8, 12, 16, 32],
    )
    assert straddle._compute_graph_draft_steps() == {
        1: 5,
        4: 5,
        8: 5,
        12: 5,
        16: 3,
        32: 3,
    }

    # K=0 tail still captures with >= 1 step; propose() returns early for K=0.
    zero_tail = _make_dflash_stub(
        schedule=[(1, 8, 5), (9, 32, 0)],
        captured_reqs=[1, 8, 16, 32],
    )
    assert zero_tail._compute_graph_draft_steps() == {1: 5, 8: 5, 16: 1, 32: 1}


def test_compute_graph_draft_steps_disabled_under_dp_or_static():
    dp_spec = _make_dflash_stub(
        dp_size=2,
        schedule=[(1, 8, 5), (9, 32, 3)],
        captured_reqs=[1, 8, 16, 32],
    )
    assert dp_spec._compute_graph_draft_steps() == {}

    static_spec = _make_dflash_stub(
        schedule=None,
        captured_reqs=[1, 8, 16, 32],
    )
    assert static_spec._compute_graph_draft_steps() == {}


def test_dflash_generate_draft_caps_sample_rows_and_matches_prefix():
    num_reqs, n_spec, k_active, hidden = 4, 7, 3, 8
    spec = DFlashSpeculator.__new__(DFlashSpeculator)
    spec.num_speculative_steps = n_spec
    spec.sample_indices = torch.arange(num_reqs * n_spec, dtype=torch.int64)
    spec.sample_pos = torch.arange(10, 10 + num_reqs * n_spec, dtype=torch.int64)
    spec.sample_idx_mapping = torch.repeat_interleave(
        torch.arange(num_reqs, dtype=torch.int64), n_spec
    )
    spec.sample_col = torch.arange(n_spec, dtype=torch.int32).repeat(num_reqs)
    spec.temperature = torch.zeros(num_reqs)
    spec.seeds = torch.zeros(num_reqs, dtype=torch.int64)
    spec.draft_logits = None
    spec.draft_tokens = torch.full((num_reqs, n_spec), -9, dtype=torch.int64)

    hidden_out = torch.arange(num_reqs * n_spec * hidden, dtype=torch.float32).view(
        num_reqs * n_spec, hidden
    )
    spec._run_model = lambda *args, **kwargs: hidden_out

    seen: list[tuple[int, int]] = []

    def fake_sample_draft(
        h, pos, idx_map, temp, seeds, col, draft_logits, *, num_steps
    ):
        seen.append((h.shape[0], num_steps))
        return h[:, 0].to(torch.int64) + pos * 100 + col.to(torch.int64)

    spec.sample_draft = fake_sample_draft

    spec._generate_draft(num_reqs, num_reqs * n_spec, None, None, None)
    full_tokens = spec.draft_tokens.clone()

    spec.draft_tokens.fill_(-9)
    spec._generate_draft(
        num_reqs, num_reqs * n_spec, None, None, None, num_draft_steps=k_active
    )

    assert seen == [(num_reqs * n_spec, n_spec), (num_reqs * k_active, k_active)]
    assert torch.equal(spec.draft_tokens[:, :k_active], full_tokens[:, :k_active])


class _FakeDSparkModel:
    def __init__(self, hidden: int, vocab: int, rank: int):
        torch.manual_seed(0)
        self.lm_head = torch.randn(vocab, hidden)
        self.w1 = torch.randn(vocab, rank)
        self.w2 = torch.randn(vocab, rank)
        self.conf_proj = torch.randn(hidden + rank)
        self.has_recurrent_markov_head = False
        self.draft_logits_rows: list[int] = []
        self.markov_bias_calls = 0

    def compute_draft_logits(self, h: torch.Tensor) -> torch.Tensor:
        self.draft_logits_rows.append(h.shape[0])
        return h @ self.lm_head.T

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.w1[token_ids]

    def markov_bias(self, embed: torch.Tensor) -> torch.Tensor:
        self.markov_bias_calls += 1
        return embed @ self.w2.T

    def apply_markov_bias_gathered(
        self,
        embed: torch.Tensor,
        logits: torch.Tensor,
        base_values: torch.Tensor,
        draft_indices: torch.Tensor,
    ) -> torch.Tensor:
        self.markov_bias_calls += 1
        bias = torch.bmm(self.w2[draft_indices], embed.unsqueeze(-1)).squeeze(-1)
        logits.scatter_(1, draft_indices, base_values + bias)
        return logits

    def map_draft_to_target(self, ids: torch.Tensor) -> torch.Tensor:
        return ids

    def compute_confidence(
        self, hidden: torch.Tensor, markov_embeds: torch.Tensor
    ) -> torch.Tensor:
        feats = torch.cat([hidden, markov_embeds], dim=-1)
        return torch.sigmoid(feats @ self.conf_proj)


@pytest.mark.parametrize("draft_topk", [None, 4])
def test_dspark_sample_sequential_caps_head_and_markov_loop(draft_topk):
    num_reqs, n_spec, k_active, hidden, vocab, rank = 3, 7, 3, 8, 16, 4
    model = _FakeDSparkModel(hidden, vocab, rank)
    spec = DSparkSpeculator.__new__(DSparkSpeculator)
    spec.model = model
    spec.num_speculative_steps = n_spec
    spec._draft_topk = draft_topk
    spec.draft_logits = None
    spec.acceptance_estimator = None
    spec.use_confidence_head = True
    spec._fuse_markov_bias = False
    spec._step_cols = torch.arange(n_spec, dtype=torch.int32)
    spec._anchor_idx = torch.arange(num_reqs, dtype=torch.int64) * n_spec
    spec.input_buffers = SimpleNamespace(
        input_ids=torch.arange(num_reqs * n_spec, dtype=torch.int64) % vocab
    )
    spec.sample_indices = torch.arange(num_reqs * n_spec, dtype=torch.int64)
    spec.sample_idx_mapping = torch.repeat_interleave(
        torch.arange(num_reqs, dtype=torch.int64), n_spec
    )
    spec.sample_pos = torch.arange(1, 1 + num_reqs * n_spec, dtype=torch.int64)
    spec.draft_tokens = torch.full((num_reqs, n_spec), -1, dtype=torch.int64)
    spec.draft_token_confidence_probs = torch.full((num_reqs, n_spec), 0.5)

    torch.manual_seed(42)
    head_hidden = torch.randn(num_reqs * n_spec, hidden)

    spec._sample_sequential(num_reqs, head_hidden)
    full_tokens = spec.draft_tokens.clone()
    full_conf = spec.draft_token_confidence_probs.clone()
    assert model.draft_logits_rows == [num_reqs * n_spec]
    assert model.markov_bias_calls == n_spec

    model.draft_logits_rows.clear()
    model.markov_bias_calls = 0
    spec.draft_tokens.fill_(-1)
    spec.draft_token_confidence_probs.fill_(0.5)

    spec._sample_sequential(num_reqs, head_hidden, num_draft_steps=k_active)
    assert model.draft_logits_rows == [num_reqs * k_active]
    assert model.markov_bias_calls == k_active
    assert torch.equal(spec.draft_tokens[:, :k_active], full_tokens[:, :k_active])
    torch.testing.assert_close(
        spec.draft_token_confidence_probs[:, :k_active], full_conf[:, :k_active]
    )
    assert torch.equal(
        spec.draft_token_confidence_probs[:, k_active:],
        torch.zeros(num_reqs, n_spec - k_active),
    )


def test_dflash_propose_cudagraph_guard_falls_back_when_k_exceeds_graph(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as df_mod

    num_reqs, n_spec = 12, 7
    spec = _make_dflash_stub(
        max_num_reqs=32,
        n_spec=n_spec,
        schedule=[(1, 8, 5), (9, 32, 3)],
        captured_reqs=[1, 8, 12, 16, 32],
    )
    spec._graph_draft_steps = spec._compute_graph_draft_steps()
    assert spec._graph_draft_steps[12] == 3

    spec.context_kv_only = False
    spec.pcp_manager = None
    spec.draft_kv_cache_group_id = 0
    spec.draft_kv_cache_group_ids = [0]
    spec.attn_groups = [[SimpleNamespace(kernel_block_stride=0, kernel_block_size=0)]]
    spec.block_tables = SimpleNamespace(
        input_block_tables=[None],
        block_sizes=[16],
        cp_rank=0,
        cp_interleave=1,
        slot_mappings=torch.zeros(1, num_reqs * n_spec, dtype=torch.int64),
    )
    spec.dcp_size = 1
    spec.input_buffers = SimpleNamespace()
    spec.context_positions = None
    spec._context_slot_mappings = [None]
    spec.sample_indices = None
    spec.sample_pos = None
    spec.sample_idx_mapping = None
    spec.temperature = None
    spec.seeds = None
    spec.parallel_drafting_token_id = 0
    spec.max_num_tokens = 256
    spec.sample_from_anchor = True
    spec.dp_rank = 0
    spec.vllm_config = SimpleNamespace(
        parallel_config=None, model_config=SimpleNamespace(max_model_len=1024)
    )
    spec.supports_decode_metadata_update = True
    spec._group_causal = True
    spec.kv_cache_config = None
    spec.draft_tokens = torch.zeros(32, n_spec, dtype=torch.int64)

    monkeypatch.setattr(df_mod, "prepare_dflash_inputs", lambda *a, **k: None)
    monkeypatch.setattr(
        df_mod, "build_slot_mappings_by_layer", lambda *a, **k: None
    )
    fake_desc = SimpleNamespace(
        cg_mode=CUDAGraphMode.FULL, num_reqs=12, num_tokens=12 * n_spec
    )
    monkeypatch.setattr(
        df_mod, "dispatch_cg_and_sync_dp", lambda *a, **k: (fake_desc, None)
    )

    events: list[tuple[str, int | None]] = []
    spec._prepare_graph_replay = lambda *a, **k: events.append(("replay_prep", None))
    spec._map_kernel_block_tables = lambda: None
    spec._prepare_eplb_forward = lambda *a, **k: None
    spec.query_cudagraph_manager.run_fullgraph = lambda d: events.append(
        ("run_fullgraph", d.num_reqs)
    )
    spec._store_hidden_states = lambda *a, **k: None
    spec.prepare_context_anchor = lambda *a, **k: None
    spec._precompute_context_kv = lambda *a, **k: None
    spec._build_uniform_attn_metadata = lambda *a, **k: None
    spec._generate_draft = lambda *a, **k: events.append(
        ("eager_generate", k.get("num_draft_steps"))
    )

    input_batch = SimpleNamespace(
        num_reqs=num_reqs,
        num_tokens=num_reqs * 4,
        seq_lens_cpu_upper_bound=torch.full((num_reqs,), 32, dtype=torch.int32),
        query_start_loc=None,
    )
    common = (
        input_batch,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )

    # num_speculative_tokens == 3 <= graph_steps[12] == 3 -> uses FULL CUDA graph.
    spec.propose(*common, num_speculative_tokens=3)
    assert events == [("replay_prep", None), ("run_fullgraph", 12)]

    # num_speculative_tokens == 5 > graph_steps[12] == 3 -> safely falls back to eager.
    events.clear()
    spec.propose(*common, num_speculative_tokens=5)
    assert events == [("eager_generate", 5)]

