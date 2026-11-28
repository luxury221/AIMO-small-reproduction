"""Independent complete transport audit exposed to the runtime qualifier."""
from relation_equivalence_solution.measurement_audit import audit_record


def inspect_record(record, tokenizer, config, generation_config, core, problem):
    vocabulary = int(getattr(config, 'text_config', config).vocab_size)
    result = audit_record(record, tokenizer, vocabulary, problem)
    if result[0]:
        if record['control'] != {'exact_duplicate_matrices': False, 'identical_first_label_prediction_rows': True}:
            raise RuntimeError('Shared causal-prefix proof and honest absent duplicate proof required.')
    elif record['control'] is not None:
        raise RuntimeError('Ineligible inputs cannot invent control observations.')
    return result
