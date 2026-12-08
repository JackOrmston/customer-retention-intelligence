# Initial architecture

Seeded simulation -> dated subscription, usage, billing and support events -> validated Parquet tables -> point-in-time features -> chronological train/validation/test -> baseline and classifier -> Streamlit dashboard.

Initial scope: organisation-level cancellation within 90 days, acquisition and recurring revenue analytics, interpretable risk scores. Use a fictional collaboration SaaS. Separate cancellation from trial non-conversion. Avoid using future events or latent simulator state as features. Defer database server, MLflow and production monitoring until justified. Dataset scale and simulator parameters remain to be tested.

The current Forma dashboard uses cached in-memory views of the same synthetic
processing layers. See the [dashboard architecture and model boundaries](dashboard_design.md).
