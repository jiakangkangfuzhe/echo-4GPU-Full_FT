# -*- coding: utf-8 -*-
"""Cleaned public release for Echo-style full fine-tuning on LLaMA-series models.

Private model weights, datasets, checkpoints, and server-specific paths are not included.
Set MODEL_PATH and DATA_DIR via environment variables or CLI arguments.
"""

import os
import re
import math
import random
import argparse
from typing import Iterable, Optional, List, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from datasets import load_from_disk, load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.modeling_utils import unwrap_model



torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True



def load_gsm8k_local_or_hf(data_dir: str):
    if data_dir and os.path.exists(data_dir):
        ds = load_from_disk(data_dir)
    else:
        ds = load_dataset("gsm8k", "main")

    def fmt(e):
        return {"x": f"Q: {e['question']}\nA: ", "y": e["answer"]}

    ds = ds.map(fmt, remove_columns=[c for c in ds["train"].column_names if c not in []])
    return ds["train"]


def tokenize_sft(ds, tokenizer, max_length: int):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def tok_batch(examples):
        xs, ys = examples["x"], examples["y"]
        full_texts = [x + " " + y + tokenizer.eos_token for x, y in zip(xs, ys)]
        prompt_texts = [x + " " for x in xs]

        enc = tokenizer(full_texts, truncation=True, max_length=max_length, padding=False, add_special_tokens=True)
        p_enc = tokenizer(prompt_texts, truncation=True, max_length=max_length, padding=False, add_special_tokens=True)

        labels, prompt_lens, lengths, n_supervised = [], [], [], []
        for ids, am, pids in zip(enc["input_ids"], enc["attention_mask"], p_enc["input_ids"]):
            pl = min(len(pids), len(ids))
            lab = ids.copy()
            for i in range(pl):
                lab[i] = -100
            for i, m in enumerate(am):
                if m == 0:
                    lab[i] = -100
            labels.append(lab)
            prompt_lens.append(pl)
            lengths.append(len(ids))
            n_supervised.append(sum(v != -100 for v in lab))

        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
            "prompt_len": prompt_lens,
            "length": lengths,
            "n_supervised": n_supervised,
        }

    ds = ds.map(tok_batch, batched=True, remove_columns=ds.column_names, desc="tokenize GSM8K")
    ds = ds.filter(lambda e: e["n_supervised"] > 0, desc="filter empty-supervision samples")
    ds = ds.remove_columns(["n_supervised"])
    return ds


class CausalSFTCollator:
    def __init__(self, tokenizer, pad_to_multiple_of: int = 8, label_pad_token_id: int = -100):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of
        self.label_pad_token_id = label_pad_token_id
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

    def __call__(self, features):
        input_ids = [f["input_ids"] for f in features]
        attention_mask = [f["attention_mask"] for f in features]
        labels = [f["labels"] for f in features]
        prompt_len = [f["prompt_len"] for f in features]

        max_len = max(len(x) for x in input_ids)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of

        pad_id = int(self.tokenizer.pad_token_id)

        def pad(seq, val):
            return seq + [val] * (max_len - len(seq))

        return {
            "input_ids": torch.tensor([pad(x, pad_id) for x in input_ids], dtype=torch.long),
            "attention_mask": torch.tensor([pad(x, 0) for x in attention_mask], dtype=torch.long),
            "labels": torch.tensor([pad(x, self.label_pad_token_id) for x in labels], dtype=torch.long),
            "prompt_len": torch.tensor(prompt_len, dtype=torch.long),
        }



ECHO_STATE = {"enabled": False, "z": None, "mask": None}


def set_echo_state(z=None, token_mask=None):
    if z is None or token_mask is None:
        ECHO_STATE["enabled"] = False
        ECHO_STATE["z"] = None
        ECHO_STATE["mask"] = None
    else:
        ECHO_STATE["enabled"] = True
        ECHO_STATE["z"] = z
        ECHO_STATE["mask"] = token_mask


class EchoRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def extract_layer_idx(name: str):
    m = re.search(r"\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def get_llama_layers(model: nn.Module):
    m = unwrap_model(model)
    if hasattr(m, "model") and hasattr(m.model, "layers"):
        return m.model.layers
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        bm = m.base_model.model
        if hasattr(bm, "model") and hasattr(bm.model, "layers"):
            return bm.model.layers
    raise RuntimeError(f"Cannot locate LLaMA layers from model type: {type(m)}")


def resolve_layers(layer_ids: Iterable[int], n_layers: int) -> List[int]:
    out = []
    for x in layer_ids:
        i = n_layers + int(x) if int(x) < 0 else int(x)
        if i < 0 or i >= n_layers:
            raise ValueError(f"layer id {x} -> {i} out of range, n_layers={n_layers}")
        out.append(i)
    return out


def install_echo_full_injection(
    model: nn.Module,
    target_layers: Iterable[int] = (4, 5, 6, 7),
    target_modules: Iterable[str] = ("q_proj", "v_proj"),
    bottleneck_r: int = 64,
    injection_scale: float = 1.0,
    gate_bias: float = -4.0,
):

    layers = get_llama_layers(model)
    n_layers = len(layers)
    target_layers = set(resolve_layers(target_layers, n_layers))
    target_modules = tuple(target_modules)
    hidden_size = int(unwrap_model(model).config.hidden_size)

    target_items = []
    for name, module in list(model.named_modules()):
        if ".echo_" in name:
            continue
        if not isinstance(module, nn.Linear):
            continue
        short_name = name.split(".")[-1]
        if short_name not in target_modules:
            continue
        li = extract_layer_idx(name)
        if li is None or li not in target_layers:
            continue
        if getattr(module, "_echo_patched", False):
            continue
        target_items.append((name, module))

    patched = 0
    for name, module in target_items:
        out_dim = module.out_features
        device = module.weight.device
        dtype = module.weight.dtype

        module.echo_norm = EchoRMSNorm(hidden_size, device=device, dtype=dtype)
        module.echo_mlp = nn.Sequential(
            nn.Linear(hidden_size, bottleneck_r, bias=False, device=device, dtype=dtype),
            nn.Tanh(),
            nn.Linear(bottleneck_r, out_dim, bias=False, device=device, dtype=dtype),
        )
        module.echo_gate = nn.Sequential(
            nn.Linear(hidden_size, bottleneck_r, bias=False, device=device, dtype=dtype),
            nn.Tanh(),
            nn.Linear(bottleneck_r, out_dim, bias=True, device=device, dtype=dtype),
        )
        module.echo_scale = nn.Parameter(torch.tensor(float(injection_scale), device=device, dtype=dtype))

        with torch.no_grad():
            nn.init.normal_(module.echo_mlp[0].weight, std=5e-4)
            nn.init.zeros_(module.echo_mlp[2].weight)
            nn.init.normal_(module.echo_gate[0].weight, std=5e-4)
            nn.init.zeros_(module.echo_gate[2].weight)
            nn.init.constant_(module.echo_gate[2].bias, gate_bias)

        orig_forward = module.forward

        def make_forward(orig_f):
            def echo_forward(self, x):
                out = orig_f(x)
                if not ECHO_STATE["enabled"]:
                    return out
                z, mask = ECHO_STATE["z"], ECHO_STATE["mask"]
                if z is None or mask is None:
                    return out
                z = z.to(device=out.device, dtype=self.echo_mlp[0].weight.dtype)
                z = self.echo_norm(z)
                inj = self.echo_mlp(z) * torch.sigmoid(self.echo_gate(z)) * self.echo_scale
                if out.dim() == 3:
                    B, T, D = out.shape
                    inj = inj.unsqueeze(1).expand(B, T, D)
                    inj = inj * mask.to(out.device, out.dtype).unsqueeze(-1)
                    return out + inj
                if out.dim() == 2:
                    return out + inj.mean(dim=0, keepdim=True).to(out.dtype)
                return out
            return echo_forward

        module.forward = make_forward(orig_forward).__get__(module, module.__class__)
        module._echo_patched = True
        patched += 1

    print(f"[Echo-FT] patched {patched} full-FT Linear modules, layers={sorted(target_layers)}, targets={target_modules}")


def masked_kd(logits_student, logits_teacher, mask, T: float = 2.0):
    if mask.dtype != torch.bool:
        mask = mask.bool()
    if mask.sum() == 0:
        return logits_student.new_tensor(0.0)
    ls = logits_student / T
    lt = logits_teacher / T
    logp_s = F.log_softmax(ls, dim=-1)
    p_t = F.softmax(lt, dim=-1)
    kl_tok = (p_t * (torch.log(p_t + 1e-8) - logp_s)).sum(dim=-1)
    return kl_tok[mask].mean() * (T * T)


def linear_p(step: int, max_steps: int, p_start: float, p_end: float):
    if max_steps <= 1:
        return float(p_end)
    r = min(max(step / float(max_steps - 1), 0.0), 1.0)
    return float(p_start + (p_end - p_start) * r)


class EchoFTTrainer(Trainer):
    def __init__(
        self,
        *args,
        echo_source_layers=(-8, -7, -6, -5),
        p_echo_start=1.0,
        p_echo_end=0.1,
        kd_lambda=1.0,
        kd_T=2.0,
        answer_only=True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.echo_source_layers = list(echo_source_layers)
        self.p_echo_start = float(p_echo_start)
        self.p_echo_end = float(p_echo_end)
        self.kd_lambda = float(kd_lambda)
        self.kd_T = float(kd_T)
        self.answer_only = bool(answer_only)
        self._layers_cache = None
        self._src_abs_cache = None

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        set_echo_state(None, None)
        if isinstance(inputs, dict) and "prompt_len" in inputs:
            inputs = dict(inputs)
            inputs.pop("prompt_len", None)
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)

    def _echo_dummy(self, model):
        d = 0.0
        for n, p in model.named_parameters():
            if p.requires_grad and "echo_" in n:
                d = d + p.sum() * 0.0
        return d

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        prompt_len = inputs.pop("prompt_len", None)
        if not model.training:
            set_echo_state(None, None)
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

        device = inputs["input_ids"].device
        max_steps = int(getattr(self.state, "max_steps", 0) or 1)
        p = linear_p(int(self.state.global_step), max_steps, self.p_echo_start, self.p_echo_end)

        if (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0:
            do_echo_val = 1 if random.random() < p else 0
        else:
            do_echo_val = 0
        do_echo_tensor = torch.tensor(do_echo_val, dtype=torch.long, device=device)
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(do_echo_tensor, src=0)
        do_echo = bool(do_echo_tensor.item())

        if not do_echo:
            set_echo_state(None, None)
            out = model(**inputs, use_cache=False, return_dict=True)
            loss = torch.nan_to_num(out.loss, nan=0.0, posinf=0.0, neginf=0.0) + self._echo_dummy(model)
            return (loss, out) if return_outputs else loss

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        labels = inputs["labels"]
        B, Tseq = input_ids.shape

        token_mask = ((labels != -100) & attention_mask.bool()) if self.answer_only else attention_mask.bool()
        has_sup = torch.tensor(1 if token_mask.sum().item() > 0 else 0, dtype=torch.long, device=device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(has_sup, op=dist.ReduceOp.MIN)
        if int(has_sup.item()) == 0:
            set_echo_state(None, None)
            out = model(**inputs, use_cache=False, return_dict=True)
            loss = torch.nan_to_num(out.loss, nan=0.0, posinf=0.0, neginf=0.0) + self._echo_dummy(model)
            return (loss, out) if return_outputs else loss

        if prompt_len is not None:
            idx = prompt_len.to(device=device, dtype=torch.long).clamp(min=1, max=Tseq) - 1
        else:
            first_sup = token_mask.long().argmax(dim=1)
            last_attn = attention_mask.long().sum(dim=1).clamp(min=1, max=Tseq) - 1
            idx = torch.where(token_mask.any(dim=1), (first_sup - 1).clamp(min=0), last_attn).clamp(min=0, max=Tseq - 1)
        batch_idx = torch.arange(B, device=device)

        if self._layers_cache is None:
            layers = get_llama_layers(model)
            self._layers_cache = layers
            self._src_abs_cache = resolve_layers(self.echo_source_layers, len(layers))
        layers = self._layers_cache
        src_abs = self._src_abs_cache

        captured = [None] * len(src_abs)
        handles = []

        def make_hook(i):
            def hook(module, inp, out):
                h = out[0] if isinstance(out, (tuple, list)) else out
                captured[i] = h[batch_idx, idx, :].detach()
            return hook

        for i, li in enumerate(src_abs):
            handles.append(layers[li].register_forward_hook(make_hook(i)))

        set_echo_state(None, None)
        try:
            out_off = model(**inputs, use_cache=False, return_dict=True)
        finally:
            for h in handles:
                h.remove()
        loss_off = torch.nan_to_num(out_off.loss, nan=0.0, posinf=0.0, neginf=0.0)

        z = torch.stack(captured, dim=0).mean(dim=0) if all(x is not None for x in captured) else torch.zeros(
            (B, unwrap_model(model).config.hidden_size), device=device, dtype=out_off.logits.dtype
        )

        set_echo_state(z, token_mask.to(dtype=torch.float32))
        try:
            out_on = model(**inputs, use_cache=False, return_dict=True)
        finally:
            set_echo_state(None, None)

        loss_on = torch.nan_to_num(out_on.loss, nan=0.0, posinf=0.0, neginf=0.0)
        kd = masked_kd(out_off.logits, out_on.logits.detach(), token_mask, T=self.kd_T)
        loss = loss_off + loss_on + self.kd_lambda * kd + self._echo_dummy(model)

        if self.accelerator.is_main_process and self.state.global_step % max(1, self.args.logging_steps) == 0:
            self.log({
                "loss_off": float(loss_off.detach().float().item()),
                "loss_on": float(loss_on.detach().float().item()),
                "loss_kd": float(kd.detach().float().item()),
                "p_echo": float(p),
                "do_echo": 1.0,
            })
        return (loss, out_off) if return_outputs else loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, default="echo", choices=["ft", "echo"])
    p.add_argument("--model_name_or_path", type=str, default=os.environ.get("MODEL_PATH", "/path/to/llama3.2-1b"))
    p.add_argument("--data_dir", type=str, default=os.environ.get("DATA_DIR", "/path/to/gsm8k"))
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--num_train_epochs", type=float, default=3)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--per_device_train_batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deepspeed", type=str, default=None, help="Optional DeepSpeed config path.")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--target_layers", type=str, default="4,5,6,7")
    p.add_argument("--source_layers", type=str, default="-8,-7,-6,-5")
    p.add_argument("--target_modules", type=str, default="q_proj,v_proj")
    p.add_argument("--echo_bottleneck_r", type=int, default=64)
    p.add_argument("--echo_scale", type=float, default=1.0)
    p.add_argument("--echo_gate_bias", type=float, default=-4.0)
    p.add_argument("--p_echo_start", type=float, default=1.0)
    p.add_argument("--p_echo_end", type=float, default=0.1)
    p.add_argument("--kd_lambda", type=float, default=1.0)
    p.add_argument("--kd_T", type=float, default=2.0)
    return p.parse_args()


def csv_ints(s: str):
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def csv_strs(s: str):
    return [x.strip() for x in s.split(",") if x.strip()]


def main():
    args = parse_args()
    set_seed(args.seed)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
        device_map=None,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    for p in model.parameters():
        p.requires_grad = True

    if args.mode == "echo":
        install_echo_full_injection(
            model,
            target_layers=csv_ints(args.target_layers),
            target_modules=csv_strs(args.target_modules),
            bottleneck_r=args.echo_bottleneck_r,
            injection_scale=args.echo_scale,
            gate_bias=args.echo_gate_bias,
        )

    if local_rank == 0:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"[Params] trainable={trainable:,} / total={total:,} ({trainable/total:.4%})")

    train_ds = load_gsm8k_local_or_hf(args.data_dir)
    train_ds = tokenize_sft(train_ds, tokenizer, args.max_length)

    collator = CausalSFTCollator(tokenizer, pad_to_multiple_of=8)

    targs = TrainingArguments(
        output_dir=args.output_dir,
        logging_dir=os.path.join(args.output_dir, "logs"),
        overwrite_output_dir=True,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        bf16=args.bf16,
        tf32=True,
        optim="adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        evaluation_strategy="no",
        save_strategy="steps",
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        group_by_length=True,
        length_column_name="length",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        report_to="none",
        seed=args.seed,
        deepspeed=args.deepspeed,
    )

    trainer_cls = EchoFTTrainer if args.mode == "echo" else Trainer
    trainer_kwargs: Dict[str, Any] = dict(
        model=model,
        args=targs,
        train_dataset=train_ds,
        data_collator=collator,
        tokenizer=tokenizer,
    )
    if args.mode == "echo":
        trainer_kwargs.update(dict(
            echo_source_layers=csv_ints(args.source_layers),
            p_echo_start=args.p_echo_start,
            p_echo_end=args.p_echo_end,
            kd_lambda=args.kd_lambda,
            kd_T=args.kd_T,
            answer_only=True,
        ))

    trainer = trainer_cls(**trainer_kwargs)
    trainer.train()

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    if local_rank == 0:
        print(f"[Done] saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
