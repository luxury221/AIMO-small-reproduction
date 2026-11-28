# Local cached-readout reconstruction

This kit reconstructs the fixed V3 relation readout (32 cached records), the V3 answer-agreement fallback (31 cached records), and the generic64 combined readout (30 fixed training records). It runs three fits in total, with no search, model loading, answer generation or network request.

Use Python 3.13.9 with the direct packages in requirements.txt. Installing dependencies is a separate action; this script does not install or download anything. In the extracted kit directory, run:

    python -I -B reproduce.py --output PATH_TO_A_NEW_RESULT_DIRECTORY

The output path must not exist. Results report numeric differences from the original readouts and decision parity. The generic64 comparison also uses all43 already-exposed cached feature records. These are reproduction checks, not new accuracy estimates. The fallback deployment applies a fixed outer Boolean negation, which is preserved in the comparison.

The main relation fit penalizes the intercept and uses group/class weights. The fallback uses group/class weights with an unpenalized sklearn intercept. Generic64 uses an unweighted training-only scaler and an unpenalized sklearn intercept. These training definitions are deliberately preserved.

This does not recreate model inference, hidden states, raw probability profiles, NF4 answers, label production or the full historical environment. It does not reproduce an independent generalization result or establish White-Box Award eligibility. The package contains cached derived features, training labels and identifiers, but no problem text, model weights or credentials. PROVENANCE.json records source hashes; the manifest detects accidental content changes, not adversarial modification of the manifest itself.

LOCAL ONLY: upstream official data terms and the release license for authored code remain unresolved. Do not upload or redistribute this kit until those terms and author permissions are settled. No new license is granted by this README. The original official submission packages remain unchanged.
