---
name: research-reporting
description: Write a research proposal from the accepted specification and read evidence.
---

Use for drafting and for targeted revisions guided by the latest review findings. Inputs are a ResearchSpecification, original topic,
read evidence and optional review defects. Return a proposal string in the requested language.
Include motivation, research question, falsifiable hypothesis, controls, metrics, feasible procedure,
limitations and negative-result interpretation. Cite paper/evidence IDs exactly as supplied.
Separate established observations, proposed mechanisms and assumptions. Make missing materials explicit.
Preserve the user's scope and valid content during revision. Never invent experiments or findings.
Complete when the research design is actionable and evidence boundaries are explicit. If input is
insufficient, deliver a scoped draft with missing evidence. Escalations are runtime-controlled.
Do not use for external publication, sending messages or modifying evidence.

During agent_revision return both proposal and the complete updated specification according to the runtime schema. Update all changed hypotheses, mechanisms, methodology, baselines, metrics and limitations together. The narrative and specification must describe the same final design. State inconclusive outcomes explicitly; failure to reject is not equivalence. Cite exact read paper IDs and never claim an abstract-only literature gap establishes global novelty.
