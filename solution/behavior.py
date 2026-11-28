"""Label-free answer consistency under two meaning-preserving prompt edits."""
from __future__ import annotations

import re
from fractions import Fraction

import torch

from signals import MAX_TOKENS, render, variants

REASONING_TOKENS = 512
FINAL_TOKENS = 96
SCHEMA = 'answer-consistency-v1-512-96'


def boxed(text):
    answers = []
    for match in re.finditer(r'\\(?:boxed|fbox)\s*\{', text):
        start, depth = match.end(), 1
        for i in range(start, len(text)):
            depth += (text[i] == '{') - (text[i] == '}')
            if depth == 0:
                answers.append(text[start:i])
                break
    return answers[-1] if answers else None


def canonical_answer(value):
    if value is None:
        return None
    value = re.sub(r'\\(?:left|right|,|!|;|quad|qquad)', '', value)
    value = re.sub(r'\s+', '', value).strip('$').rstrip('.')
    if not value:
        return None
    # Parse only a small numeric grammar, never evaluate generated code.
    number = r'[+-]?\d+(?:\.\d+)?'
    fraction = re.fullmatch(r'\\(?:dfrac|tfrac|frac)\{(' + number + r')\}\{(' + number + r')\}', value)
    try:
        if fraction:
            return str(Fraction(fraction[1]) / Fraction(fraction[2]))
        if re.fullmatch(number, value.replace(',', '')):
            return str(Fraction(value.replace(',', '')))
        if re.fullmatch(number + '/' + number, value):
            a, b = value.split('/')
            return str(Fraction(a) / Fraction(b))
    except (ValueError, ZeroDivisionError):
        return None
    return value


def final_region(prompt, generated):
    full = prompt + generated
    if full.rfind('<think>') > full.rfind('</think>'):
        return ''
    return generated.rsplit('</think>', 1)[-1]


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts, limit):
    device = model.get_input_embeddings().weight.device
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    eos = model.generation_config.eos_token_id
    stops = {tokenizer.eos_token_id, *(eos if isinstance(eos, list) else [eos])} - {None}
    encoded = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    width = max(map(len, encoded))
    tokens = torch.tensor([[pad] * (width - len(ids)) + ids for ids in encoded], device=device)
    attention = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in encoded], device=device)
    generated = model.generate(input_ids=tokens, attention_mask=attention,
                               max_new_tokens=limit, do_sample=False, use_cache=True,
                               pad_token_id=pad, eos_token_id=sorted(stops))
    stops.add(pad)
    results = []
    for continuation in generated[:, width:].tolist():
        end = next((i for i, token in enumerate(continuation) if token in stops), len(continuation))
        continuation = continuation[:end]
        results.append((tokenizer.decode(continuation, skip_special_tokens=False), len(continuation)))
    return results


@torch.inference_mode()
def solve_views(model, tokenizer, texts):
    prompts = [render(tokenizer, text + '\n\nSolve the problem. Put your final answer in \\boxed{...}.') for text in texts]
    prompts = [tokenizer.decode(tokenizer.encode(p, add_special_tokens=False)[-MAX_TOKENS:],
                                skip_special_tokens=False) for p in prompts]
    initial = generate_batch(model, tokenizer, prompts, REASONING_TOKENS)
    views, forced_prompts, forced_indices = [], [], []
    for i, (prompt, (raw, length)) in enumerate(zip(prompts, initial)):
        answer = canonical_answer(boxed(final_region(prompt, raw)))
        forced = answer is None
        views.append({'answer': answer, 'reasoning_tokens': length, 'hit_budget': length >= REASONING_TOKENS,
                      'forced': forced, 'reasoning': raw, 'forced_final': ''})
        if forced:
            # Preserve role separators; only generation stop tokens were removed.
            history = prompt + raw
            if history.rfind('<think>') > history.rfind('</think>'):
                history += '\n</think>\n'
            forced_prompts.append(history + '\nFinal answer: \\boxed{')
            forced_indices.append(i)
    if forced_prompts:
        for i, (final_text, _) in zip(forced_indices, generate_batch(model, tokenizer, forced_prompts, FINAL_TOKENS)):
            views[i]['forced_final'] = final_text
            views[i]['answer'] = canonical_answer(boxed('\\boxed{' + final_text))
    return views


def summarize(views):
    answers = [v['answer'] for v in views]
    valid = sum(a is not None for a in answers)
    agree = sum(answers[i] is not None and answers[i] == answers[j]
                for i, j in [(0, 1), (0, 2), (1, 2)])
    # Predeclared rule: all three parsed answers must agree. Missing answers
    # are protocol failures, retained explicitly in every development report.
    return {'valid_answers': valid, 'agree_pairs': agree, 'prediction': agree == 3,
            'forced_answers': sum(v['forced'] for v in views),
            'budget_hits': sum(v['hit_budget'] for v in views)}


def extract_behavior(model, tokenizer, problem):
    views = solve_views(model, tokenizer, variants(problem))
    return {'schema': SCHEMA, 'views': views, **summarize(views)}


def extract_behavior_batch(model, tokenizer, problems):
    """At most two problems, each retaining its original three ordered views."""
    if not problems:
        return []
    if len(problems) > 2:
        raise ValueError('At most two problems per fallback batch.')
    if len(problems) == 1:
        return [extract_behavior(model, tokenizer, problems[0])]
    texts = [text for problem in problems for text in variants(problem)]
    if len(texts) != 3 * len(problems):
        raise RuntimeError('Exactly three original views per problem required.')
    combined = solve_views(model, tokenizer, texts)
    if len(combined) != len(texts):
        raise RuntimeError('Incomplete generated fallback views.')
    results = []
    for start in range(0, len(combined), 3):
        views = combined[start:start + 3]
        results.append({'schema': SCHEMA, 'views': views, **summarize(views)})
    return results
