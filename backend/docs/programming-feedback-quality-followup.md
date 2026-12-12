# Programming-feedback case follow-up

## Search record

Targeted source discovery on 8 December 2026 used combinations of “introductory programming”, “delayed posttest/retention”, “unaided transfer”, “LLM feedback”, “human feedback”, “feedback timing” and “intelligent tutoring”. The current comparison covers the closest studies retrieved by this targeted search. A publication-level originality claim needs a documented search across ACM DL, ERIC and other relevant indexes, including eligibility and exclusions, with full methods/results checked.

| Study | Comparison | Endpoint and follow-up | Design and bearing on the proposed contribution |
|---|---|---|---|
| [Bergh et al. (2026)](https://arxiv.org/abs/2609.21194) | ChatGPT assistance versus conventional web search during introductory C tasks | Immediate and 48-hour cued recall | Between-groups experiment. Shows why assisted performance and recall need separate measures. The proposed comparison is scripted human feedback and a different endpoint, four-week unaided transfer. |
| [Heickal and Lan (2026)](https://proceedings.mlr.press/v339/heickal26a.html) | AI hints, AI-generated failing examples, or no AI feedback on incorrect Python submissions | Correct completion, attempts and convergence in course labs | Randomized classroom protocol. Informs intervention delivery and logging. The listed comparison lacks a scripted human-feedback arm. |
| [Xiao and Zhang (2026)](https://www.nature.com/articles/s41599-026-08030-0) | Four combinations of ChatGPT hints and solutions | Retention and transfer across the study. Exact assessment timing needs confirmation from the methods. | Reported quasi-experimental Jupyter study. The contribution can build on this distinction in feedback content. |
| [Scholz et al. (2025)](https://arxiv.org/html/2507.00406v1) | Evaluation of pedagogical feedback on sample student requests and code | Feedback rated by eight secondary-school teachers | Informs fidelity criteria and categories of feedback. The outcomes are teacher ratings. |
| [Liu (2026)](https://www.mdpi.com/2076-3417/16/13/6455) | Code and report performance before and after GPAS-based polishing | Immediate code/report quality | The body reports code d=1.56 and report d=0.92. The abstract orders the outcomes differently. Use results rather than the abstract for the mapping. |

## Candidate revised design

**Question and contribution.** In a CS1 course, what is the effect of assigning a pedagogically aligned automatic-hint policy versus standardized human feedback on four-week unaided transfer? The contribution is a comparison of two deployable feedback policies on a different endpoint from completion, polish and cued recall. State this as a contribution relative to the papers above.

**Assignment and intervention.** Randomize lab sections within instructor or timetable blocks using a prespecified allocation sequence. Prespecify the automated prompt, available context, safety fallback, and a human feedback rubric with the same scope, allowable hint depth and feedback access window. Measure actual latency and fidelity across arms. The primary contrast estimates the effect of the policies as delivered. A separate randomized manipulation of latency is required to distinguish the timing effect. Adaptive content and hybrid feedback are secondary follow-up studies.

**Primary outcome and analysis.** Four weeks after instruction, assess unaided transfer using comparable but unfamiliar tasks, scored by blinded reviewers on a prespecified scale from 0 to 100. Use the intention-to-treat difference in means, adjusted for prior achievement and randomization block, with uncertainty accounting for section clustering and the number of sections. Prespecify scoring reliability, retention and missing-data procedures. Treat delayed retention on practiced content separately from transfer to new tasks.

**Decision and feasibility.** Start with a pilot to test assessment equivalence, fidelity and recruitment and estimate score SD, ICC, section size variation and attrition. Use these values to simulate the final blocked cluster design. Choose the number of sections based on the prespecified primary contrast and precision. Prespecify a noninferiority estimand and margin only if instructors can justify an educational tolerance and recruitment supports the required precision. For an automatic-minus-human difference, an interval above the negative margin supports noninferiority, an interval below it supports inferiority relative to the margin, and an interval crossing it is inconclusive. The old 24-section plan and 5–6 point estimate are excluded from confirmatory recruitment assumptions. Seek course access, recruitment approval and ethics review before assignment.

**Mechanism.** Compare parallel unaided tasks immediately and at follow-up. Record feedback uptake, independent corrections and scored self-explanations. An improvement in assisted lab output alongside weaker unaided performance is consistent with help dependence. A clear difference in independent error correction provides a contrasting prediction. These secondary indicators are exploratory until the mechanism itself is experimentally manipulated.

## Running the scoring and review checks

Save the original and revised proposals with the page's Markdown export where available. Build a JSON array of frozen cases with id, topic, proposal, evidence (a list of source excerpts), and optional pair. Both drafts in a pair must share exactly the same evidence packet. Include four to six drafts from archived runs with matching frozen snapshots. Use IDs that reveal neither the version nor the generator, and keep the lookup separately.

From backend, run:

    python -m app.quality_calibration panel.json --reviewer qwen4-max --reviewer MODEL_ID --output scores.json

Choose a different configured model ID. For local Windows use, set MODEL_CATALOG_FILE to model_catalog.json if the process does not already pick it up, and invoke backend's .venv Python. This repository's ignored tmp/quality-calibration-panel.json is the prepared seven-case local panel for the current run. Keep the existing saved proposal unmodified. An unknown provider outcome requires checking provider usage before submitting another paid run. To add human scoring, supply --human human.json. Key that file by case ID. Each record contains scores keyed by the exact seven rubric criterion names. For defect recall, optionally include expected_defects and reviewer_detected_defects, with the latter holding two lists in reviewer order, annotated from each reviewer’s written findings. Reviewers receive the proposal and the same excerpts, without model names or old scores. The output records hashes, reviewers, criteria, score differences and human-reference error when human scores are supplied.

To verify the live review chain, rebuild the local Compose stack and resubmit the same topic in autonomous mode:

    docker compose -f compose.local.yaml -p research-local up -d --build
 Inspect agent_review, agent_revision and agent_revision_check in the job artifacts. Use the fixed review regression as evidence that triggering a revision exercises verification. Use the live run to confirm provider formatting and recorded delivery. For an encoding check, export raw response bytes with Invoke-WebRequest -OutFile and decode explicitly as UTF-8 before comparing with the browser and downloaded Markdown.
