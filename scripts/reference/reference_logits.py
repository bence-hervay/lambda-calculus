"""Reference scores of a Llama released on Hugging Face, from PyTorch.

Run as
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -I reference_logits.py MODEL_DIR PROMPTS OUT_DIR [--steps N] [--double] [--keep-type] [--hidden]

For every line of PROMPTS (one prompt a line, taken literally), writes
OUT_DIR/case-KK/ with
  prompt.txt        the prompt
  ids.txt           line 1: the prompt's ids, line 2: the ids generated greedily
  prompt.f32        positions x vocabulary scores after each prompt position
  steps.f32         steps x vocabulary scores before each generated token,
                    every step recomputed from the whole text (no cache)
  steps.f64         the same with the model widened to float64 (--double)
  prompt.f64        prompt.f32's scores from the float64 model (--double)
  hidden.f64        (layers + 1) x positions x width: the stream after the
                    embedding and after every layer, on the prompt, from the
                    float64 model (--double --hidden). The last entry is
                    after the final normalisation, not the raw stream after
                    the last layer.
--keep-type is for BitNet: its normalisation, its rounding of activations
and its table of rotary cosines and sines compute in float32 whatever type
the model has, so the model "widened to float64" is a mixture. With
--keep-type all three compute in the type of their input, by the same
formulas, so --double is binary64 throughout and float32 is unchanged
(steps.f32 must come out byte for byte the same with and without it).
They restate the forward methods of transformers' BitNetRMSNorm, ActQuant
and BitNetRotaryEmbedding (Apache-2.0), changing only the type they compute
in.
  summary.txt       per step: the chosen id and its text, the five highest
                    scores, how far the cached pass is from the recomputed
                    one, and how far float32 is from float64
All files of numbers are little-endian, row after row.
The weights are widened from the file's bfloat16 to float32 exactly; nothing
is fetched from the hub; no remote code is trusted.
"""
import argparse
import os
import sys

import numpy
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def widen(model, dtype):
    """Every floating tensor of the model, and every module's own note of its
    type, to `dtype`. A model whose loader leaves some tensors in the file's
    type (BitNet's stay bfloat16, and its loader refuses `.float()` and
    `.double()`) is widened tensor by tensor; for a Llama at float32 this
    changes nothing."""
    for module in model.modules():
        for parameter in module._parameters.values():
            if parameter is not None and parameter.is_floating_point():
                parameter.data = parameter.data.to(dtype)
        for name, buffer in list(module._buffers.items()):
            if buffer is not None and buffer.is_floating_point():
                module._buffers[name] = buffer.to(dtype)
        if isinstance(vars(module).get("dtype"), torch.dtype):
            module.dtype = dtype


def keep_type():
    """BitNet's normalisation, its rounding of activations and its rotary
    table, in the type of their input instead of float32. The formulas are
    the model's: the rotary angles as the comment below says; x times
    the reciprocal root of (the mean of its squares plus epsilon) times the
    gain; and x scaled by 127 over its largest magnitude (at least 1e-5),
    rounded to the nearest integer, ties to even, clamped to -128..127, and
    divided by the scale again."""
    from transformers.integrations import bitnet
    from transformers.models.bitnet import modeling_bitnet

    def normalise(self, hidden_states):
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states

    def quantise(ctx, activation):
        scale = 127 / activation.abs().max(dim=-1, keepdim=True).values.clamp_(min=1e-5)
        return (activation * scale).round().clamp(-128, 127) / scale

    def rotary(self, x, position_ids):
        # Pair i of a head turns by position * base^(-2i / width); the table
        # holds the angles twice, entry i paired with entry i + width/2.
        width = 2 * self.inv_freq.shape[0]
        base = self.config.rope_parameters["rope_theta"]
        inverse = 1.0 / (base ** (torch.arange(0, width, 2, dtype=x.dtype) / width))
        angles = position_ids[..., None].to(x.dtype) * inverse
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos(), angles.sin()

    modeling_bitnet.BitNetRotaryEmbedding.forward = rotary
    modeling_bitnet.BitNetRMSNorm.forward = normalise
    bitnet.ActQuant.forward = staticmethod(quantise)


def scores(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids]), use_cache=False).logits[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("prompts")
    parser.add_argument("out_dir")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--double", action="store_true")
    parser.add_argument("--keep-type", action="store_true")
    parser.add_argument("--hidden", action="store_true")
    arguments = parser.parse_args()
    if arguments.keep_type:
        keep_type()

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(arguments.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        arguments.model_dir, dtype=torch.float32, local_files_only=True, trust_remote_code=False
    )
    widen(model, torch.float32)
    model.eval()
    prompts = [line.rstrip("\n") for line in open(arguments.prompts, encoding="utf-8") if line.strip()]

    cases = []
    for number, prompt in enumerate(prompts):
        directory = os.path.join(arguments.out_dir, f"case-{number:02d}")
        os.makedirs(directory, exist_ok=True)
        prompt_ids = tokenizer(prompt)["input_ids"]
        with open(os.path.join(directory, "prompt.txt"), "w", encoding="utf-8") as file:
            file.write(prompt + "\n")
        on_prompt = scores(model, prompt_ids)
        on_prompt.numpy().astype("<f4").tofile(os.path.join(directory, "prompt.f32"))

        ids = list(prompt_ids)
        rows = []
        cached_gap = []
        past = None
        fed = 0
        for _ in range(arguments.steps):
            row = scores(model, ids)[-1]
            with torch.no_grad():
                out = model(input_ids=torch.tensor([ids[fed:]]), past_key_values=past, use_cache=True)
            past = out.past_key_values
            fed = len(ids)
            cached_gap.append(float((out.logits[0, -1] - row).abs().max()))
            rows.append(row)
            ids.append(int(row.argmax()))
        generated = ids[len(prompt_ids):]
        torch.stack(rows).numpy().astype("<f4").tofile(os.path.join(directory, "steps.f32"))
        with open(os.path.join(directory, "ids.txt"), "w") as file:
            file.write(" ".join(map(str, prompt_ids)) + "\n" + " ".join(map(str, generated)) + "\n")
        cases.append((directory, prompt, prompt_ids, generated, rows, cached_gap))
        print(f"case {number:02d}: {len(prompt_ids)} prompt ids, text {tokenizer.decode(ids)!r}", flush=True)

    wide_gap = {}
    if arguments.double:
        widen(model, torch.float64)
        for directory, prompt, prompt_ids, generated, rows, _ in cases:
            scores(model, prompt_ids).numpy().astype("<f8").tofile(os.path.join(directory, "prompt.f64"))
            if arguments.hidden:
                with torch.no_grad():
                    out = model(input_ids=torch.tensor([prompt_ids]), use_cache=False, output_hidden_states=True)
                torch.stack([state[0] for state in out.hidden_states]).numpy().astype("<f8").tofile(
                    os.path.join(directory, "hidden.f64")
                )
            wide = []
            gaps = []
            for step in range(len(generated)):
                row = scores(model, prompt_ids + generated[:step])[-1]
                wide.append(row)
                gaps.append(float((row - rows[step].double()).abs().max()))
            torch.stack(wide).numpy().astype("<f8").tofile(os.path.join(directory, "steps.f64"))
            wide_gap[directory] = (gaps, [int(row.argmax()) for row in wide])

    for directory, prompt, prompt_ids, generated, rows, cached_gap in cases:
        with open(os.path.join(directory, "summary.txt"), "w", encoding="utf-8") as file:
            file.write(f"prompt {prompt!r}\nprompt ids {prompt_ids}\n")
            file.write(f"torch {torch.__version__}, float32, {torch.get_num_threads()} threads\n")
            file.write(
                f"attention {getattr(model.config, '_attn_implementation', None)},"
                f" keep-type {arguments.keep_type}\n"
            )
            for step, row in enumerate(rows):
                top = torch.topk(row, 5)
                line = (
                    f"step {step:2d} id {generated[step]:5d} {tokenizer.decode([generated[step]])!r:14s}"
                    f" top5 {[(int(i), round(float(v), 4)) for v, i in zip(top.values, top.indices)]}"
                    f" margin {float(top.values[0] - top.values[1]):.4f}"
                    f" cached-recomputed {cached_gap[step]:.2e}"
                )
                if directory in wide_gap:
                    gaps, wide_ids = wide_gap[directory]
                    line += f" float32-float64 {gaps[step]:.2e} float64-argmax {wide_ids[step]}"
                file.write(line + "\n")
    print("done", file=sys.stderr)


main()
