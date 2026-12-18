"""LLM tests run only if the model is already in the local Hugging Face cache (never downloads)."""
import numpy as np
import pytest

pytest.importorskip("transformers")
from huggingface_hub import try_to_load_from_cache  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"
if not isinstance(try_to_load_from_cache(MODEL, "config.json"), str):
    pytest.skip(f"{MODEL} not in local cache", allow_module_level=True)

from coldrec.data import make_synthetic  # noqa: E402
from coldrec.llm import LLMReranker, add_lora, train_lora  # noqa: E402


@pytest.fixture(scope="module")
def rr():
    return LLMReranker(MODEL, make_synthetic(n_users=50, n_items=60, seed=0).items)


def test_cached_prefix_scoring_matches_full_prompts(rr):
    history, cands = [1, 2, 3, 4], [5, 6, 7, 8, 9, 10]
    a = rr.score_user(history, cands)
    b = rr.score_pairs([history] * len(cands), cands)
    assert np.allclose(a, b, atol=0.15), (a, b)   # bf16 rounding differs slightly between paths
    assert np.corrcoef(a, b)[0, 1] > 0.99
    # float32 output layer: scores are not rounded to the bfloat16 grid (steps of 1/16), so no ties
    assert len(np.unique(a)) == len(cands) and not np.allclose(a * 16, np.round(a * 16))


def test_lora_training_step_reduces_loss_on_tiny_set(rr):
    import pandas as pd
    info = add_lora(rr, r=4, alpha=8)
    assert 0 < info["trainable_params"] < 0.05 * info["total_params"]
    ex = pd.DataFrame({"history": [[1, 2, 3]] * 16, "item_idx": [10, 11] * 8, "label": [1, 0] * 8})
    cost, log = train_lora(rr, ex, ex, lr=1e-3, batch_size=4, grad_accum=1, eval_every=1000, log=lambda s: None)
    assert log.val_loss.iloc[-1] < log.val_loss.iloc[0]
