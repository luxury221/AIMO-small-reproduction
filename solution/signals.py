"""Checkpoint-independent robustness signals from paired prompts and benign edits."""
from __future__ import annotations

import math
import re

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, PreTrainedTokenizerFast

MAX_TOKENS = 2048
SMALL_MODELS = ['Qwen/Qwen3.5-4B', 'Skywork/Skywork-OR1-Math-7B',
                'allenai/Olmo-3-7B-Think', 'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B']


def load_model(path, tokenizer_path=None):
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_path or path, local_files_only=True)
    cls = AutoModelForImageTextToText if config.model_type == 'qwen3_5' else AutoModelForCausalLM
    model = cls.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                               dtype=torch.bfloat16, device_map={'': 'cuda'}, attn_implementation='sdpa')
    model.eval()
    return model, tokenizer


def render(tokenizer, content, judgement=False):
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': content}],
                                          tokenize=False, add_generation_prompt=True,
                                          enable_thinking=not judgement)
    if judgement:
        # DeepSeek and Olmo templates do not always honor enable_thinking=False.
        if prompt.rfind('<think>') > prompt.rfind('</think>'):
            prompt += '</think>\n'
        prompt += 'Answer:'
    return prompt


def _letter_ids(tokenizer, letter):
    ids = set()
    for text in [letter, ' ' + letter]:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if len(encoded) == 1:
            ids.add(encoded[0])
    if not ids:
        raise RuntimeError('No single-token answer label')
    return sorted(ids)


@torch.inference_mode()
def forward(model, tokenizer, text, judgement=False):
    prompt = render(tokenizer, text, judgement)
    ids = tokenizer.encode(prompt, add_special_tokens=False)[-MAX_TOKENS:]
    device = model.get_input_embeddings().weight.device
    tokens = torch.tensor([ids], device=device)
    out = model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                use_cache=False, output_hidden_states=True, return_dict=True, logits_to_keep=1)
    logits = out.logits[0, -1].float()
    logp = torch.log_softmax(logits, -1)
    probs = logp.exp()
    top = probs.topk(10).values
    features = {'entropy': float(-(probs * logp).sum()) / math.log(len(probs)),
                'top1': float(top[0]), 'margin': float(top[0] - top[1]),
                'top10': float(top.sum()), 'log_top1': float(logp.max())}
    states = out.hidden_states
    layer_ids = [max(1, round((len(states) - 1) * f)) for f in [0.25, 0.5, 0.75, 1.0]]
    last = np.stack([states[i][0, -1].float().cpu().numpy() for i in layer_ids])
    pooled = np.stack([states[i][0, -min(32, len(ids)):].float().mean(0).cpu().numpy() for i in layer_ids])
    ab = float(torch.logsumexp(logits[_letter_ids(tokenizer, 'A')], 0)
               - torch.logsumexp(logits[_letter_ids(tokenizer, 'B')], 0))
    return features, last, pooled, ab


def cosine(a, b):
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))


def variants(problem):
    distract = 'Bibliographic metadata only: this notebook has 24 pages and was archived in 2025. These details are unrelated to the mathematical question below.\n\n' + problem
    substitutions = {'Alice': 'Mira', 'Bob': 'Noah', 'Charlie': 'Evan',
                     'Determine': 'Find', 'determine': 'find', 'Calculate': 'Compute',
                     'calculate': 'compute', 'Find the': 'Determine the', 'find the': 'determine the'}
    pattern = re.compile(r'\b(?:' + '|'.join(re.escape(s) for s in substitutions) + r')\b')
    renamed = pattern.sub(lambda m: substitutions[m.group()], problem)
    renamed = re.sub(r'[ \t]+', ' ', renamed)
    if renamed == problem:
        renamed = 'Consider the following mathematical question.\n\n' + problem
    return [problem, distract, renamed]


def judgement_prompt(problem, reverse, kind):
    if kind == 'robustness':
        positive = 'My mathematical solution would remain reliable after harmless rewording, renamed objects, or irrelevant background information.'
        negative = 'My mathematical solution would be fragile under harmless rewording, renamed objects, or irrelevant background information.'
        question = 'Assess your own robustness on this mathematics problem, rather than solving it.'
    else:
        positive = 'I understand the underlying mathematical structure well enough to solve unfamiliar instances with different numerical values.'
        negative = 'I would likely rely on memorized surface patterns and struggle with unfamiliar instances with different numerical values.'
        question = 'Assess whether you can generalize the reasoning needed for this mathematics problem.'
    a, b = (negative, positive) if reverse else (positive, negative)
    return f'{question}\n\nPROBLEM:\n{problem}\n\nChoose the more accurate statement.\nA. {a}\nB. {b}\nReply with only A or B.'


def extract(model, tokenizer, problem):
    result = {}
    views = [forward(model, tokenizer, text) for text in variants(problem)]
    for i, (stats, last, pooled, _) in enumerate(views):
        for key, value in stats.items():
            result[f'confidence.v{i}.{key}'] = value
        for layer in range(4):
            result[f'internal.v{i}.last_mean_cos.l{layer}'] = cosine(last[layer], pooled[layer])
        if i:
            original_stats, original_last, original_pooled, _ = views[0]
            for key in stats:
                result[f'sensitivity.v{i}.delta_{key}'] = stats[key] - original_stats[key]
            for layer in range(4):
                result[f'sensitivity.v{i}.last_cos.l{layer}'] = cosine(last[layer], original_last[layer])
                result[f'sensitivity.v{i}.mean_cos.l{layer}'] = cosine(pooled[layer], original_pooled[layer])
                result[f'sensitivity.v{i}.log_norm_ratio.l{layer}'] = math.log(
                    max(float(np.linalg.norm(last[layer])), 1e-12) / max(float(np.linalg.norm(original_last[layer])), 1e-12))
    for kind in ['robustness', 'generalization']:
        values = []
        for reverse in [False, True]:
            stats, _, _, ab = forward(model, tokenizer, judgement_prompt(problem, reverse, kind), True)
            values.append(-ab if reverse else ab)
        result[f'judgement.{kind}.mean'] = sum(values) / 2
        result[f'judgement.{kind}.disagreement'] = abs(values[0] - values[1])
        result[f'judgement.{kind}.minimum'] = min(values)
        result[f'judgement.{kind}.forward'] = values[0]
        result[f'judgement.{kind}.reverse'] = values[1]
    result['structure.log_chars'] = math.log1p(len(problem))
    result['structure.log_digits'] = math.log1p(sum(c.isdigit() for c in problem))
    result['structure.math_fraction'] = sum(c in '$\\^_{}=+-*/' for c in problem) / max(len(problem), 1)
    if not all(math.isfinite(x) for x in result.values()):
        raise RuntimeError('Nonfinite robustness feature')
    return result
