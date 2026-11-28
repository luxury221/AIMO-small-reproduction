"""Fixed named-feature interface for certified relation symmetry."""
import math

from relation_equivalence_solution.measurement import FEATURE_NAMES, ids_sha, layout, measure


def question_layout(tokenizer, problem):
    document = layout(tokenizer, problem)
    return {'question_eligible': document['eligible'],
            'input_sha256': [state['prefix_sha256'] for state in document['states']]}


def extract(model, tokenizer, problem):
    record = measure(model, tokenizer, problem, model.get_input_embeddings().weight.device)
    record['control'] = {'exact_duplicate_matrices': record['duplicate_controls_verified'],
        'identical_first_label_prediction_rows': record['shared_first_prediction_rows_verified']} if record['layout']['eligible'] else None
    return record


def feature_map(record):
    if not record['layout']['eligible']:
        if record['features'] is not None:
            raise RuntimeError('Ineligible inputs cannot invent features.')
        return None
    vector = record['features']
    if type(vector) is not list or len(vector) != len(FEATURE_NAMES) or any(not math.isfinite(v) for v in vector):
        raise RuntimeError('Exactly the three registered finite features required.')
    return dict(zip(FEATURE_NAMES, vector))
