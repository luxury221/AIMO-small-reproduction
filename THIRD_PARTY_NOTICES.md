# Third-party inputs and terms

This inventory records located declarations, not clearance of all upstream rights.
The project MIT grant covers eligible original software only.

| Input | Source evidence | Handling |
|---|---|---|
| `aimo-interp/train-main-v2`, revision `23791d9b120132087877b0459f953d5959fc8455` | Card declares `license: other`; 82-row Parquet SHA256 `bedfb551ea0f4d95d5e70e1df7cf61395ce2d36eeba2869aba6a90fc3c198824` | No corpus or source labels redistributed; user hydrates templates from pinned rows |
| Same dataset, revision `fa8af758c6519fc97a9d0bd9017feb6f12232b52` | 94-row Parquet SHA256 `e18eb44207e7987781ec2ff214793196038442bdc1466fdf5498f3e87ec58285`; same declaration | Same handling; row indices and problem hashes retained |
| Author-generated numerical measurements | Model IDs, source hashes and collection metadata retained | Numeric caches excluded from MIT; no raw activations or generated answers bundled |
| Qwen3.5-4B | Revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`; located Apache 2.0 declaration | Weights acquired separately under upstream terms |
| DeepSeek-R1-0528-Qwen3-8B | Revision `6e8885a6ff5c1dc5201574c8fd700323f23c25fa`; located MIT declaration | No weights bundled |
| Olmo-3-7B-Think | Revision `d97e442d7cc678210054dbcc9b440894d62c89a4`; Apache 2.0 model-card metadata | Consult exact upstream terms; no weights bundled |
| Skywork-OR1-Math-7B | Revision `fcef970f1d10682f13c182b280146a194ed57d1e`; linked code repository has Apache 2.0, which does not independently bind the pinned weights | No weight-license clearance asserted |
| Runtime dependencies | PyTorch, Transformers, Accelerate, NumPy, SciPy, scikit-learn, PyArrow, threadpoolctl and others installed upstream | No binary distributions bundled; their original terms apply |

Dataset: <https://huggingface.co/datasets/aimo-interp/train-main-v2>.
Main-track inference, the report PDF and NeurIPS template are outside this
Small-track export. Private author declarations and platform-ID mappings are also
excluded.
