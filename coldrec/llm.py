"""Phase 2, step 3: an LLM as a Yes/No reranker, and LoRA fine-tuning of it.

Score of (user, candidate) = logit("Yes") - logit("No") at the answer position (computed in float32
from the final hidden state, see `LLMReranker.__init__`), i.e. the log-odds
the model gives to "the user would like this movie". Reranking sorts the 50 candidates by it.

Prompt layout (Qwen chat template, thinking disabled):
    <|im_start|>user\n  [history + question]  [Movie: candidate. Genres: ...]<|im_end|>\n
    <|im_start|>assistant\n<think>\n\n</think>\n\n          <- the next token is scored
Everything up to the candidate line is the PREFIX (same for all 50 candidates of a user); the rest is
the SUFFIX. Inputs are always token ids prefix + suffix, built the same way in training and at
inference, so the two never disagree.

Speed: at inference the prefix is run once per user and its key/value cache is reused for the 50
suffixes (`score_user`), about 4-5x fewer tokens than 50 full prompts. `score_pairs` scores full
prompts and is used for training-time validation and to test that the cached path gives the same
numbers.

Training: LoRA adapters on every attention and MLP projection; loss = binary cross-entropy on the
Yes-minus-No logit, so training optimises exactly the score used for reranking.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fnn

from .examples import QUESTION, describe_item

SENTINEL = "<<<CANDIDATE>>>"


def device_and_dtype():
    if torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def memory_gb(device) -> float:
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    return float("nan")


class LLMReranker:
    def __init__(self, model_name: str, items: pd.DataFrame, adapter_path: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device, self.dtype = device_and_dtype()
        self.items = items
        self.tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, local_files_only=True, dtype=self.dtype)
        if adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
        self.model = model.to(self.device).eval()
        self.yes, self.no = self.tok.encode("Yes"), self.tok.encode("No")
        assert len(self.yes) == 1 and len(self.no) == 1, "Yes/No must be single tokens"
        self.yes, self.no = self.yes[0], self.no[0]
        # The model runs in bfloat16, whose logits near 10 move in steps of 1/16: Yes-minus-No scores
        # then take only ~30 distinct values in a 50-item list and tie constantly. So the output layer is
        # applied by hand in float32: capture its input (the final hidden state) with a hook and take the
        # dot product with (W[Yes] - W[No]) in float32.
        self._head = self.model.get_output_embeddings()
        self._head.register_forward_hook(lambda mod, inp, out: setattr(self, "_hidden", inp[0]))
        template = self.tok.apply_chat_template([{"role": "user", "content": SENTINEL}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
        self.head, self.tail = template.split(SENTINEL)
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self._prefix_cache: dict[tuple, list[int]] = {}

    # ---- prompt pieces ---------------------------------------------------------------------
    def prefix_ids(self, history) -> list[int]:
        key = tuple(history)
        if key not in self._prefix_cache:
            liked = "\n".join(f"- {describe_item(self.items, j)}" for j in history)
            text = f"{self.head}A user liked these movies, oldest first:\n{liked}\n\n{QUESTION}\n"
            self._prefix_cache[key] = self.tok.encode(text)
        return self._prefix_cache[key]

    def suffix_ids(self, candidate: int) -> list[int]:
        r = self.items.iloc[candidate]
        return self.tok.encode(f"Movie: {describe_item(self.items, candidate)}. Genres: {', '.join(r.genres)}"
                               f"{self.tail}")

    def _yes_no(self, hidden):
        w = self._head.weight
        return hidden.float() @ (w[self.yes].float() - w[self.no].float())

    # ---- scoring ----------------------------------------------------------------------------
    def forward_pairs(self, histories, candidates):
        """Yes-minus-No logit for full prompts (left-padded batch). Differentiable."""
        seqs = [self.prefix_ids(h) + self.suffix_ids(c) for h, c in zip(histories, candidates)]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), self.pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, L - len(s):], mask[i, L - len(s):] = torch.tensor(s), 1
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                   position_ids=pos.to(self.device), logits_to_keep=1)
        return self._yes_no(self._hidden[:, -1])

    @torch.no_grad()
    def score_pairs(self, histories, candidates, batch_size=32) -> np.ndarray:
        out = []
        for i in range(0, len(candidates), batch_size):
            out.append(self.forward_pairs(histories[i:i + batch_size], candidates[i:i + batch_size]).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def score_user(self, history, candidates) -> np.ndarray:
        """Score all candidates of one user, running the shared prefix once (KV cache reuse)."""
        from transformers import DynamicCache
        pre = torch.tensor([self.prefix_ids(history)], device=self.device)
        cache = DynamicCache()
        self.model(input_ids=pre, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache.batch_repeat_interleave(len(candidates))
        sufs = [self.suffix_ids(c) for c in candidates]
        S, P = max(map(len, sufs)), pre.shape[1]
        ids = torch.full((len(sufs), S), self.pad, dtype=torch.long)
        smask = torch.zeros((len(sufs), S), dtype=torch.long)
        for i, s in enumerate(sufs):                       # right padding: real tokens never see pads
            ids[i, :len(s)], smask[i, :len(s)] = torch.tensor(s), 1
        mask = torch.cat([torch.ones((len(sufs), P), dtype=torch.long), smask], 1)
        pos = torch.arange(P, P + S).expand(len(sufs), S)
        self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                   position_ids=pos.to(self.device), past_key_values=cache, use_cache=True)
        last = torch.tensor([len(s) - 1 for s in sufs], device=self.device)
        return self._yes_no(self._hidden[torch.arange(len(sufs), device=self.device), last]).cpu().numpy()

    def score_lists(self, histories: dict, users, cand_items: np.ndarray, log=print):
        """Scores (len(users), n) for each user's candidate list, plus seconds per user."""
        scores = np.zeros(cand_items[users].shape)
        sync(self.device)
        t0 = time.perf_counter()
        for r, u in enumerate(users):
            scores[r] = self.score_user(histories[u], cand_items[u].tolist())
            if (r + 1) % 100 == 0:
                log(f"    scored {r + 1}/{len(users)} users ({(time.perf_counter() - t0) / (r + 1):.2f}s/user)")
        sync(self.device)
        return scores, (time.perf_counter() - t0) / len(users)


def add_lora(rr: LLMReranker, r=16, alpha=32, dropout=0.05):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    rr.model = get_peft_model(rr.model, cfg)
    trainable = sum(p.numel() for p in rr.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in rr.model.parameters())
    return dict(lora_r=r, lora_alpha=alpha, lora_dropout=dropout, trainable_params=trainable, total_params=total)


@torch.no_grad()
def evaluate_examples(rr: LLMReranker, ex: pd.DataFrame, batch_size=32) -> dict:
    from sklearn.metrics import roc_auc_score
    rr.model.eval()
    z = rr.score_pairs(list(ex.history), list(ex.item_idx), batch_size)
    y = ex.label.values
    loss = float(Fnn.binary_cross_entropy_with_logits(torch.tensor(z), torch.tensor(y, dtype=torch.float32)))
    return dict(val_loss=loss, val_auc=float(roc_auc_score(y, z)), val_acc=float(((z > 0) == y).mean()))


def evaluate_sets(rr, val) -> dict:
    """`val` is one DataFrame or a dict {name: DataFrame}; metrics of named sets get the name as prefix."""
    if isinstance(val, pd.DataFrame):
        return evaluate_examples(rr, val)
    return {f"{name}_{k}": v for name, df in val.items() for k, v in evaluate_examples(rr, df).items()}


def train_lora(rr: LLMReranker, train: pd.DataFrame, val, lr=2e-4, batch_size=8, grad_accum=2,
               warmup_frac=0.03, eval_every=500, seed=0, log=print) -> tuple[dict, pd.DataFrame]:
    """One epoch of LoRA training. Returns (cost summary, training log)."""
    torch.manual_seed(seed)
    order = np.random.default_rng(seed).permutation(len(train))
    params = [p for p in rr.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    n_steps = math.ceil(len(order) / (batch_size * grad_accum))
    warm = max(1, int(warmup_frac * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (n_steps - s) / max(1, n_steps - warm))))
    hist, peak, step, running, eval_s = [], 0.0, 0, [], 0.0   # eval_s: validation time, not training
    hist.append(dict(step=0, **evaluate_sets(rr, val)))
    log(f"    step 0/{n_steps}: {hist[-1]}")
    sync(rr.device)
    t0 = time.perf_counter()
    rr.model.train()
    for b, start in enumerate(range(0, len(order), batch_size)):
        idx = order[start:start + batch_size]
        z = rr.forward_pairs([train.history.iloc[i] for i in idx], [int(train.item_idx.iloc[i]) for i in idx])
        y = torch.tensor(train.label.values[idx], dtype=torch.float32, device=rr.device)
        loss = Fnn.binary_cross_entropy_with_logits(z, y)
        (loss / grad_accum).backward()
        running.append(loss.item())
        if (b + 1) % grad_accum == 0 or start + batch_size >= len(order):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
            step += 1
            peak = max(peak, memory_gb(rr.device))
            if step % eval_every == 0 or step == n_steps:
                sync(rr.device)
                e0 = time.perf_counter()
                train_s = e0 - t0 - eval_s
                hist.append(dict(step=step, train_loss=float(np.mean(running)), elapsed_s=train_s,
                                 **evaluate_sets(rr, val)))
                eval_s += time.perf_counter() - e0
                running = []
                log(f"    step {step}/{n_steps}: {hist[-1]}")
                rr.model.train()
    sync(rr.device)
    rr.model.eval()
    train_s = hist[-1]["elapsed_s"]
    return dict(train_seconds=train_s, train_examples=len(train), optimizer_steps=n_steps,
                examples_per_second=len(train) / train_s, peak_memory_gb=peak, lr=lr,
                batch_size=batch_size * grad_accum), pd.DataFrame(hist)
