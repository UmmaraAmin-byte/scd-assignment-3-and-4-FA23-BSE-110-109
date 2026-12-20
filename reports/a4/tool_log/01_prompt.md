Tool: Claude (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), Claude app, 20 Dec 2026.

PROMPT (exact text):

You are helping on our CSE325 project, the Python package noshow-risk (Python 3.13, scikit-learn 1.9.1).
Repository files you need: src/noshow_risk/training.py, scripts/train_model.py, src/noshow_risk/ai/gbt_scorer.py.

In Assignment 3 our error analysis (report Table 6.6, error type 3) found that patients who missed
earlier visits are often ranked low by the gradient-boosted model: 552 false negatives in the test
week, and within the "has missed before" group the points rule reaches 97.1% of no-shows against
38.5% for the model. Our proposed fix was monotonic constraints on prior_noshows.

Please change the code so that:
1. The HistGradientBoostingClassifier is trained with monotonic increasing constraints on
   prior_noshows and prior_noshow_rate. All other features stay unconstrained. The categorical
   features (weekday, facility_id) must not get a constraint.
2. scripts/train_model.py records the constraints in the model card.
3. GradientBoostedScorer refuses to load a model whose trained constraints differ from its
   model card.
Do not change the feature list, FEATURE_SCHEMA_VERSION, the isotonic calibration, the threshold
logic or the rule. Keep existing models (gbt-v1, whose card has no constraint field) loadable.
Return a unified diff and a short explanation.
