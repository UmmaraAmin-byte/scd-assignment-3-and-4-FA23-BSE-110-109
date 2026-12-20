RAW OUTPUT (copied unchanged from the tool):

Here is a minimal change. The constraints are defined once in training.py as a mapping from
feature name to direction, turned into the positional list scikit-learn expects, stored in the
model card, and checked by the scorer when the model is loaded.

```diff
--- a/src/noshow_risk/training.py
+++ b/src/noshow_risk/training.py
@@
 CATEGORICAL = [FEATURE_NAMES.index("weekday"), FEATURE_NAMES.index("facility_id")]
+# A4: domain knowledge - more missed visits must never lower the risk (A3 error type 3).
+MONOTONIC = {"prior_noshows": 1, "prior_noshow_rate": 1}
 HGB_PARAMS = {
@@
-def make_hgb(seed: int) -> HistGradientBoostingClassifier:
-    return HistGradientBoostingClassifier(categorical_features=CATEGORICAL, random_state=seed, **HGB_PARAMS)
+def monotonic_cst(constraints: dict[str, int] | None = None) -> list[int]:
+    """Positional constraint list for scikit-learn (1 increasing, -1 decreasing, 0 none)."""
+    constraints = MONOTONIC if constraints is None else constraints
+    unknown = set(constraints) - set(FEATURE_NAMES)
+    if unknown:
+        raise ValueError(f"unknown features in monotonic constraints: {sorted(unknown)}")
+    cst = [int(constraints.get(name, 0)) for name in FEATURE_NAMES]
+    if any(v not in (-1, 0, 1) for v in cst):
+        raise ValueError("monotonic constraints must be -1, 0 or 1")
+    if any(cst[i] != 0 for i in CATEGORICAL):
+        raise ValueError("categorical features cannot have a monotonic constraint")
+    return cst
+
+
+def make_hgb(seed: int, constraints: dict[str, int] | None = None) -> HistGradientBoostingClassifier:
+    return HistGradientBoostingClassifier(
+        categorical_features=CATEGORICAL,
+        monotonic_cst=monotonic_cst(constraints),
+        random_state=seed,
+        **HGB_PARAMS,
+    )
@@
-def train_bundle(train_x, train_y, cal_x, cal_y, seed: int) -> dict:
+def train_bundle(train_x, train_y, cal_x, cal_y, seed: int, constraints: dict[str, int] | None = None) -> dict:
     """Gradient-boosted trees + isotonic calibration on a separate set + explainer."""
-    model = make_hgb(seed).fit(matrix(train_x), train_y.to_numpy())
+    model = make_hgb(seed, constraints).fit(matrix(train_x), train_y.to_numpy())
--- a/scripts/train_model.py
+++ b/scripts/train_model.py
@@
 from noshow_risk.training import (
+    MONOTONIC,
     choose_thresholds,
@@
         "params": {"seed": args.seed},
+        "monotonic_constraints": dict(MONOTONIC),
         "feature_schema_version": FEATURE_SCHEMA_VERSION,
--- a/src/noshow_risk/ai/gbt_scorer.py
+++ b/src/noshow_risk/ai/gbt_scorer.py
@@
         bundle = joblib.load(model_path)
         self._model = bundle["model"]
+        expected = [int(self.card.get("monotonic_constraints", {}).get(n, 0)) for n in FEATURE_NAMES]
+        trained = getattr(self._model, "monotonic_cst", None)
+        trained = [0] * len(FEATURE_NAMES) if trained is None else [int(v) for v in trained]
+        if trained != expected:
+            raise ModelIntegrityError("model constraints do not match the model card")
         self._calibrator = bundle["calibrator"]
```

Explanation:
- MONOTONIC names the two history features; monotonic_cst() converts it to the positional list,
  rejects unknown names, values other than -1/0/1 and constraints on categorical features.
- The card stores the constraints, so the registry shows how each model was trained.
- The scorer compares the trained estimator's monotonic_cst with the card after the checksum
  check. A card without the field means "no constraints", so gbt-v1 still loads.
- Nothing else changes: same features, schema 1.0, isotonic calibration and thresholds. Retrain
  with `python scripts/train_model.py --seed 42 --tag gbt-v2`; the NFR-02 gate still decides
  whether it becomes active.
