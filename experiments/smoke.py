"""Offline optimizer and training-loop smoke test. No weights, datasets or generated programs."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
import argparse
import sys
from copy import deepcopy
from unittest.mock import patch

import torch
from run import catalogue, command
from transformers import BatchEncoding, Qwen2Config, Qwen2ForCausalLM

torch.manual_seed(42)
torch.set_num_threads(1)


class TinyBatch:
    """Fixed pairs of distinct continuations with one success per group."""

    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, texts, **kwargs):
        ids = torch.tensor([[1, 3, 4]] * len(texts))
        return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    def apply_chat_template(self, *args, **kwargs):
        return "fixture"

    def batch_decode(self, ids, **kwargs):
        return [r"\boxed{7}" if t[0].item() == 5 else r"\boxed{9}" for t in ids]


class Fixture(Qwen2ForCausalLM):
    def generate(self, input_ids, **kwargs):
        n = len(input_ids)
        y = torch.tensor([[5, 6, 2], [8, 7, 2]] * (n // 2), device=input_ids.device)
        return torch.cat([input_ids, y], dim=1)


def model():
    return Fixture(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    )


def check_updated(before, net):
    params = list(net.parameters())
    if not all(torch.isfinite(p).all() for p in params):
        raise ValueError("Nonfinite parameter")
    if not any(not torch.equal(p, q) for p, q in zip(before, params)):
        raise ValueError("No update")


def check_commands():
    # Run each real argparse parser, then stop before loading a dataset, model or checkpoint.
    class Parsed(Exception):
        pass

    original = argparse.ArgumentParser.parse_args

    def parse(parser, *args, **kwargs):
        original(parser, *args, **kwargs)
        raise Parsed

    for row in catalogue().values():
        module = __import__(row["script"].removesuffix(".py"))
        with (
            patch.object(sys, "argv", command(row)[2:]),
            patch.object(argparse.ArgumentParser, "parse_args", parse),
        ):
            try:
                module.main()
            except Parsed:
                continue
            raise AssertionError("No CLI parser found")


def exercise():
    from exp2_continual_rl import evaluate_task, train_task, verify_countdown3
    from projection import project_gradients

    p = torch.nn.Parameter(torch.zeros(3))
    p.grad = torch.tensor([1.0, 2.0, 3.0])
    e = torch.tensor([2.0, -1.0, 1.0])
    project_gradients({"layer_00": [p]}, {id(p): e})
    torch.testing.assert_close(torch.dot(p.grad, e), torch.tensor(0.0), atol=1e-6, rtol=0)
    p.grad = -e.clone()
    project_gradients({"layer_00": [p]}, {id(p): e}, "lipg_1s")
    torch.testing.assert_close(p.grad, -e)
    assert verify_countdown3(r"\boxed{(3+4)*2}", {"nums": [2, 3, 4], "target": 14}) == 1
    example = {"task": "gsm8k", "prompt": "fixture", "gold": "7"}
    for method in ("grpo", "grpo_kl", "grpo_ent", "gipg", "lipg", "lipg_kl", "lipg_late", "lipg_1s"):
        net = model()
        base = deepcopy(net).eval()
        before = [p.detach().clone() for p in net.parameters()]
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0)
        logs = train_task(
            net,
            base,
            TinyBatch(),
            [example],
            opt,
            "cpu",
            method,
            steps=1,
            batch_prompts=2,
            group_size=2,
            max_new_tokens=3,
        )
        check_updated(before, net)
        assert len(logs) == 1 and not logs[0].get("skipped")
        result = evaluate_task(net, base, TinyBatch(), [example], "cpu")
        assert result["per_prompt_correct"] == [4] and result["pass8"] == 1


if __name__ == "__main__":
    check_commands()
    exercise()
    print("Offline method tests and all command parsers passed.")
