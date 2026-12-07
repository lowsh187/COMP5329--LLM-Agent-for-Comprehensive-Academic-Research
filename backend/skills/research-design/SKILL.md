---
name: research-design
description: Form a falsifiable research specification from bounded evidence.
---

Use after evidence discovery. Inputs are the original topic, read evidence and unresolved questions.
Produce a ResearchSpecification containing gap, question, hypothesis, mechanism, methodology,
baselines, metrics, limitations and evidence_ids. Operationalize variables, describe controls and
ablations, and explain what a negative result would teach. Scope the proposal to feasible resources.
Novelty statements must be relative to the available literature. Mark unverified generalizations.
Complete when the hypothesis can be falsified and the method and metrics can test it.
If evidence is weak, narrow claims and record what must be verified. Stronger-model routing and
additional budget are decisions of the runtime. Never execute experiments from a proposal.
Do not use for deployment, attacks, publication or changing the user's task.

Make the procedure reproducible: specify the unit of analysis, exact model or intervention, controls, schedule and measurements, sample-size/power or precision rationale, and operational decision rules. In adaptive ML studies, define training/update/test chronology, attack capabilities and budgets, and latency amortization. Non-significance alone does not falsify a superiority claim or establish equivalence. State superiority, equivalence/non-inferiority and inconclusive outcomes separately, with justified pre-specified margins. If inputs do not justify a choice, list it as unresolved rather than pretending the design is ready to execute.
