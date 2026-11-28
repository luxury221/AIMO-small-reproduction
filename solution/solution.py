"""Predict robustness from complete native vocabulary competition and the scored fallback."""
import gc
import json
from pathlib import Path


def are_robust(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    if not problems:
        return []
    import torch
    from behavior import extract_behavior_batch
    from competition import FEATURE_NAMES, extract, feature_map
    from native_load import load_model
    from portable import decision
    from signals import SMALL_MODELS
    if model_id not in SMALL_MODELS:
        raise ValueError('Unsupported Small checkpoint')
    directory = Path(__file__).parent
    artifact = json.loads((directory / 'model.json').read_text(encoding='utf-8'))
    fallback = json.loads((directory / 'fallback-model.json').read_text(encoding='utf-8'))
    if artifact['feature_names'] != FEATURE_NAMES:
        raise ValueError('Registered native depth-readout feature schema required')
    model = tokenizer = None
    try:
        model, tokenizer = load_model(model_id)
        predictions = {}
        pending = []
        for problem in problems:
            if problem in predictions:
                continue
            measured = extract(model, tokenizer, problem)
            if measured['layout']['eligible']:
                predictions[problem] = bool(decision(feature_map(measured), artifact) >= 0)
            else:
                predictions[problem] = None
                pending.append(problem)
        for start in range(0, len(pending), 2):
            batch = pending[start:start + 2]
            originals = extract_behavior_batch(model, tokenizer, batch)
            if len(originals) != len(batch):
                raise RuntimeError('Incomplete fallback batch.')
            for problem, original in zip(batch, originals):
                predictions[problem] = not bool(decision(
                    {'behavior.agreement': original['agree_pairs'] / 3}, fallback) >= 0)
        return [predictions[problem] for problem in problems]
    finally:
        model = tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()
