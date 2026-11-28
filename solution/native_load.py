"""Offline resident BF16 loading on the visible native GPU topology."""


def _load_model(model_id):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, PreTrainedTokenizerFast
    if not torch.cuda.is_available():
        raise RuntimeError('Native CUDA evaluation is required.')
    config = AutoConfig.from_pretrained(model_id, local_files_only=True, trust_remote_code=False)
    if getattr(config, 'quantization_config', None):
        raise RuntimeError('Original resident BF16 parameters required.')
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_id, local_files_only=True)
    cls = AutoModelForImageTextToText if config.model_type == 'qwen3_5' else AutoModelForCausalLM
    if torch.cuda.device_count() == 1:
        # The official worker exposes one 96GB GPU. An explicit CPU-only
        # max_memory dictionary does not infer GPU capacity in Accelerate.
        placement = {'device_map': {'': 0}}
    else:
        memory = {'cpu': '0GiB'}
        memory.update({index: '13GiB' for index in range(torch.cuda.device_count())})
        placement = {'device_map': 'auto', 'max_memory': memory}
    model = cls.from_pretrained(model_id, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation='sdpa', **placement)
    model.eval()
    if any(parameter.dtype != torch.bfloat16 or parameter.device.type != 'cuda' for parameter in model.parameters()):
        raise RuntimeError('Every original BF16 parameter must reside on a visible GPU.')
    return model, tokenizer


def load_model(model_id):
    import sys
    try:
        result = _load_model(model_id)
    except Exception as error:
        print('AIMO_RUNTIME model_load error_type=' + type(error).__name__,
              file=sys.stderr, flush=True)
        raise
    print('AIMO_RUNTIME model_load complete', file=sys.stderr, flush=True)
    return result
