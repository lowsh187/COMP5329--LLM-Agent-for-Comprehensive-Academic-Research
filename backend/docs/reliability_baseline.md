# Phase 1 baseline

Historical source commit `e55ce1b6924ebc11d786fd76a8f9b57561981eee`. The nine archived snapshots come from `backend/data/retrieval_snapshots/`. The controlled case in `backend/tests/fixtures/` contains synthetic evidence with opposing results for the same comparison. It tests conflict handling and should be reported separately from the nine archived cases.

Compare the standard workflow with the target revision enabled. Use the same generation model, embedding model, temperature, final-draft reviewer, and per-task limits across each pair.

Request configuration uses `multi_stage_with_retrieval`, `prompt_profile=default`, `pipeline_mode=full`, five papers per topic, and `target_revision=false` or `target_revision=true`.

Local configuration during baseline preparation used generation model `gpt-4o-mini`, embedding model `text-embedding-3-small`, and temperature `0.3`. Pin the evaluator and total task budgets before paid runs.

| Snapshot ID | Case | SHA-256 |
| --- | --- | --- |
| `20260522T025422Z-atom-physics-5` | Missing abstracts | `d7169974070a387c3becd564d2597fbe7e4643c8d4bb57a1674d73d6791ee07d` |
| `20260522T052107Z-the-application-of-database-in-market-management-5` | Missing abstracts | `69968c28a4373c48bd9caa301b6f06ef41b3ccb2732d0ba37f1df9be5b7cf8c2` |
| `20260524T115611Z-regularity-and-singularity-propagation-in-stochastic-partial-differential-equati-5` | Specialized methodology | `d468717439db2e48888300087b555aa7f115c559cf8c2e43b6de96379602371f` |
| `20260527T043808Z-llm-based-feedback-generation-for-programming-education-5` | Programming education | `a76826af1302811af05dc321ce5e3e0269fd19c3462a3d9b3ef920411993a34f` |
| `controlled-conflicting-feedback-5` | Synthetic conflicting evidence | `4739a0200314f1abc9aaa39cd904797f2382b51db34e2a261847141c222937d3` |
| `20260529T052558Z-interpretable-and-controllable-large-language-models-for-high-stakes-decision-ma-5` | High-stakes evaluation design | `4df30341c1db41739d10dae9304a002fd42755d0cae17759cb444eb4001fbb67` |
| `20260529T052928Z-multi-agent-reinforcement-learning-for-dynamic-resource-allocation-in-cloud-comp-5` | Cloud experiment feasibility | `43f1842803dc0e0e0e5118935fd2929bb55e15fe4ac8d8d03249dd19ad7745f2` |
| `20260529T053507Z-graph-neural-networks-for-large-scale-knowledge-discovery-in-scientific-literatu-5` | Literature discovery | `b3af9dba7d60a06e5ac5b43527345c0416996454528417fe0b28fd99428a412d` |
| `20260529T053840Z-privacy-preserving-federated-learning-for-healthcare-data-analysis-5` | Data-access feasibility | `a6923ff4e7960005bf80a656915bbbb504810855de482772c47aed99b3936a7a` |
| `20260529T054117Z-human-ai-collaboration-in-scientific-research-proposal-generation-5` | Human evaluation design | `1d7fc029fee3f525d4c077daa86c5b840ab7858cbdf703aa69e9f2fa5aea1c63` |

The four arms are the archived standard workflow and archived C3 candidate selection, followed by the upgraded standard and upgraded target revision. The runner fixes paper order, applies the same budgets and model settings, and supplies identical source abstracts to the independent reviewer across arms. Live paired scoring and human review remain pending.

Run results link `run_id`, `retrieval_snapshot_id`, and `metrics.llm_calls`. Each call records the stage, operation, model, elapsed time, provider-reported token usage, observed SDK retries, and finish reason or error class. The existing run-level token totals count completion usage for comparison with historical runs. Include the embedding calls when measuring total cost.
