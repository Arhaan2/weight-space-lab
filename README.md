# Weight Space Lab research workbench

The buildless research site opens on an overview of the MATH and IFEval experiments.
The [study index](experiment.html#study-index) links each comparison to its methods and data.
Serve this directory with a static HTTP server. Only this directory belongs in the Pages deployment.

## Study index

<!-- STUDY_INDEX_START -->
| Study | Status | Recorded outcome | Evidence |
| --- | --- | --- | --- |
| [MATH-500 · fresh layer-20 edit](math.html#comparison-heading) | Complete | Pristine solved 97/500 and the edit solved 98/500. The paired 95% interval spans -2.0 to +2.4 percentage points. | [Data](math-results.json) · [Changed-answer audit](math.html#changed-answers) |
| [MATH practice · published p50c, short controls](math.html#positive-control) | Complete | With original settings, pristine solved 8/35 and the edit solved 6/35. 112 scored responses across 4 conditions. | [Data](math-control-results.json) |
| [MATH practice · published p50c, long control](math.html#long-control-incomplete-heading) | Incomplete | 0 scored responses completed. The first pristine request timed out before the edited arm started. A paired score is unavailable. | [Data](math-control-results.json) |
| [MATH-500 · published p50c, BF16/vLLM reference](math.html#reference-control) | Deferred (CUDA) | Reference bundle prepared. 0 target generations. | [Data](math-control-results.json) |
| [IFEval held out during editing · layer-23 edit](experiment.html#harness) | Complete | Pristine strictly passed 11/32 and the edit strictly passed 8/32. | [Data](joint-comparison.json) |
| [IFEval development · directional edit in layers 19 and 22](mechanistic-v1.html#harness) | Complete | Pristine strictly passed 16/32 and the edit strictly passed 15/32. | [Data](mechanistic-v1-comparison.json) |
| [IFEval held-out subset · V1 edit](experiment.html#results?cohort=historical&view=quality&scope=heldout&model=v1) | Complete, inconclusive | 69/128 pristine vs 70/128 edited strict passes. | [Data](results.json) |
| [IFEval development · three Astra edits](experiment.html#results?cohort=historical&view=quality&scope=development&model=v2-r1) | Complete | Pristine 16/32 strict passes. Completed edits scored 16/32, 16/32, 16/32 in round order. | [Data](results.json) |
| [IFEval development · fresh baseline and fourth Astra edit](experiment.html#results?cohort=fresh&model=astra-r4&view=overview) | Complete | 16/32 pristine vs 16/32 fourth-edit strict passes. 6 model versions and 12 resource sessions. | [Data](fresh-comparison.json) |
| [Browser resources · fixed-prompt workload](experiment.html#results?cohort=historical&view=resources&model=v1) | Complete | 5 versions, 10 sessions, 600 measured requests on a fixed resource workload. | [Data](resource-study.json) |
<!-- STUDY_INDEX_END -->

The [MATH-500 answer audit](math.html#changed-answers) includes all 31 case notes. Its [downloadable report](changed-answer-audit.md) includes a Python example that reproduces the completion table from the public result file.

Maintainers can run `python3 scripts/update_study_index.py` from the research checkout after updating the canonical reports or audit. Add `--check` to verify all three indexes and the audit downloads.

## Exploring IFEval

The [IFEval study](experiment.html#harness) pairs the original model with a frozen layer-23 edit and measures compliance and resources on the same requests. The [earlier directional edit](mechanistic-v1.html#harness) used exposed development prompts.

Three additional views separate completed results, methodology and evidence. Select a
weight artifact, quality scope or resource metric to inspect actual observations,
paired baseline differences, edit operations and individual sessions. Historical
V1 held-out quality, development quality and the independent resource pilot are
never pooled. Missing measurements remain unavailable; resource means require two
completed sessions with available readings. There are no synthetic results or AI
backend calls.

The fresh cohort contains pristine, V1 and all four Astra edits. Its All versions
figure compares strict or loose compliance against twelve selectable resource
metrics. Small dots retain exact measured coordinates; connected control labels
remain selectable when results are close. Fresh and historical cohorts stay
separate, and both resource sessions remain inspectable. Methods and six primary
references are readable on the website without a README detour.

`results.json` preserves the public V1/V2 evidence and includes the full sanitized
independent resource report when available. `research-methodology.json` describes
scopes, generation, scoring, provenance and telemetry semantics. The updater embeds
both JSON files safely in `index.html`, alongside generated no-JavaScript tables.
The evidence view links complete data, source reports and `citation.cff`.
`fresh-comparison.json` and `fresh-maintenance.json` retain the new canonical
comparison and its separately bound cache-maintenance record unchanged.

Run `python3 scripts/update_results_site.py` from the repository root, then use
`--check` for read-only synchronization verification. Source-link flags are
`--source-url`, `--resource-source-url`, `--fresh-source-url`,
`--fresh-maintenance-source-url` and `--repository-base`. No inference or
browser is launched by the updater. Perform visual checks only when target resource
measurements are idle.

`harness.json` is the versioned public workflow contract, separate from historical
evidence. The updater renders its stage explorer, no-JavaScript explanation,
measurement definitions and paired-result table into `index.html`, and embeds
a script-safe copy. Import a canonical paired report with:

```sh
python -m weight_space_lab.mechanistic_study report --root STUDY --output REPORT.json
python3 scripts/update_results_site.py --joint-report REPORT.json
python3 scripts/update_results_site.py --check
```

The updater writes `joint-comparison.json` using an explicit public field list,
then renders arm totals, cost per strict pass, telemetry coverage and each request.
Prompts, answers, machine paths and arbitrary execution fields are omitted. Partial
arms stay visible; paired deltas require a completed matched comparison in the
canonical report. Missing measurements stay unavailable. Later updates reuse this
public report without needing the import flag. This is publication validation,
not an independent regrade or authentication of the original capture. Source links
use the contract's `source_base`; pin it to the actual published implementation
when releasing the harness.

Design: Taste's app-screen Achromatic ledger, seed 1571155384, adapted to the user's
explicit restrained professional direction. Apple guidance supplies feedback,
focus, navigation, reduced motion and readable fallback behavior. Existing Schibsted
Grotesk is self-hosted under the included SIL Open Font License in `assets/OFL.txt`.
No private prompts, responses, editor packets, machine paths, credentials or
session transcripts are included.
