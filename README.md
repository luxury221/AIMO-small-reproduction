# AIMO Interpretability Challenge: Small-track predictors and audits

This repository contains two frozen Small-track implementations, **Relation** and
**Sensitivity**, their original CPU fitting code, and reproducible diagnostics.
Main-track inference is outside this repository's scope.

Relation compares a necessary mathematical relation with an incompatible one when
a registered template applies. Otherwise it predicts robustness from agreement
between three generated answers. Sensitivity combines two continuation-likelihood
features with a hidden-state response ratio. Both use small, fixed logistic readouts;
they do not train language-model weights.

Validation scores came from adaptive development. They are not evidence of
accuracy on unpublished problems. On the exposed Sensitivity cache, Full and
Neutral both get 31/43 correct; all six frozen-readout corrections occur in the
30 fitting records. Additional group-exclusion refits and length/model diagnostics
examine these limitations. Diagnostic refits do not modify the frozen packages.

## Frozen inference

The original Relation implementation remains in `solution/`, with its unchanged
27-member source manifest and `scripts/build_submission.py` builder.

The exact source archives under `reproduction/frozen-inference/` are:

| Archive | SHA256 |
|---|---|
| Relation-Small.zip | `61c8a26e163db0238f58c081780f0bd31b71047ec4a56d451e11b71db8074696` |
| Sensitivity-Small.zip | `582894f1f89e37c91bf12f9ff8ffee58b4186bcaf1144e00bc6abb293d941434` |

Extract each into its own directory, preserve every member, and call
`are_robust(model_id, reasoning_effort, [problem])` from its `solution.py`.
Sensitivity supports `default` effort; Relation retains its original effort behavior.
Historical engineering-status fields inside Sensitivity's manifests remain unchanged
as part of the frozen source identity.

Four offline checkpoints are required: Qwen3.5-4B, DeepSeek-R1-0528-Qwen3-8B,
Olmo-3-7B-Think and Skywork-OR1-Math-7B. Weights are acquired separately under
upstream terms. Sensitivity pins revisions in `protocol.json`; the original Relation
loader does not enforce an immutable revision at lookup. Both preserve original
BF16 loading and GPU requirements. An 8GB GPU cannot run all four branches this way.
Retained 4090 measurements do not certify official hardware or worst-case runtime.

## Reproduce cached CPU analyses

Numerical features are provided in **label-free input templates**. The source
dataset declares `license: other`, so its problem corpus and row labels are obtained
from the pinned upstream source rather than redistributed as MIT-licensed data.
The materializer checks Parquet hashes, model IDs, row indices and problem hashes,
then restores all four original cached matrices byte for byte.

Use Python 3.13.9 and `requirements-reproduction.txt`. Supply the pinned 82-row and
94-row Parquet files, or explicitly use `--download` after reviewing upstream terms:

```text
python -I -B scripts/materialize_cached_data.py \
  --parquet-82 /path/to/82-row/train.parquet \
  --parquet-94 /path/to/94-row/train.parquet --output /new/stage

python -I -B /new/stage/cached-audit/cpu-kit/reproduce.py --output /new/readout-fits
python -I -B /new/stage/cached-audit/completion_audits.py --output /new/completion
python -I -B /new/stage/cached-audit/fallback_group_cv.py --output /new/fallback.json
```

Choose new output paths. Reconstruction checks three original readouts against
their frozen parameters. The other commands reproduce fixed exclusion, confound
and fallback diagnostics without language-model calls. These records were already
exposed during development; cross-validation does not create untouched test data.

## License and provenance

MIT applies to original project software the contributors have the right to
license. Third-party code, model weights, data, numeric caches and paper/template
materials are outside that grant; see `LICENSE-SCOPE.md` and
`THIRD_PARTY_NOTICES.md`. No weights, raw problem corpora, raw activation arrays,
private evaluation labels, SSH credentials or author-review records are bundled.

Run `python -I -B scripts/verify_release.py` to verify checksums, label-free templates
and the frozen Small archives.

Challenge: <https://aimo-interp.github.io/>. Official interface:
<https://github.com/aimo-interp/getting-started>.
