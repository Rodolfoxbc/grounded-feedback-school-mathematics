# Packaging validation

The user supplied the original source copies and historical outputs. This repository archives aggregate results and code; no new GPU results were calculated.

- Input recovery: 10/10 SHA-256 checks matched, including the raw IEEE DataPort CSV, three interaction partitions, canonical enrichment CSV, original feedback partitions, and original full feedback corpus and summary.
- Interaction partition sizes: train 243,566 (2,951 students), validation 50,017 (633 students), test 48,498 (633 students).
- Notebooks 00 and 01: successfully executed on CPU using the recovered inputs. The regenerated 39 JSONL files and full scenario membership table matched all historical checksums allowing only CRLF/LF conversion. Native manifest hash differs because the original used Windows path separators and CRLF.
- Notebook 02: lexical-only smoke test successfully executed; semantic embedding run was not rerun.
- Notebook 03–10: code cells compiled, but no GPU experiment was rerun in this packaging environment.
- The comparative performance and pedagogical context ablation figures were regenerated using the historical summaries.
- No adapter checkpoints, raw predictions or case-level metrics are included. The archived configurations may reference historical file paths or hashes. They are provenance records, not reusable execution inputs.
- Three model revisions (MiniLM in 02, Qwen in 03, MPNet in 06) were pinned to recorded values. The original model hyperparameters and analysis algorithms are preserved. For Notebook 04 the original S1-first setting remains unchanged; README instructs the user to train the seven configurations.
- Original full GPU environment metadata was recovered from run configurations. It is not a complete dependency lock.
