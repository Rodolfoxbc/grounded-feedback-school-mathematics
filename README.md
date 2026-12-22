# LLM-Generated Formative Feedback for School Mathematics

Reproducibility repository for the manuscript **Evaluating LLM-Generated Formative Feedback for School Mathematics: Reference Overlap and Sensitivity to Pedagogical Context**.

This study compares four retrieval baselines, zero-shot generation and LoRA-adapted generation using 500 educator-enriched ASSISTments feedback cases. It examines reference overlap, data quality, pedagogical context and generation-budget sensitivity. The archived summary tables are from the historical runs; they are not newly simulated results.

## Data availability

The underlying datasets are archived separately. Do not commit the downloaded interaction records or educator corpus to this repository.

- Original source: [ASSISTments Dataset 2009–2010 (IEEE DataPort)](https://doi.org/10.21227/xgb2-tb53). Use the exact original CSV, named `ASSISTments_2009_2010.csv`.
- [Original ASSISTments Skill Builder data page](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010).
- Enriched corpus: [Educator-Enriched Formative Feedback Dataset for School Mathematics Derived from ASSISTments 2009–2010 (Figshare)](https://doi.org/10.6084/m9.figshare.35465275). Download the original CSV and three JSONL partitions; do not edit these files. Dataset authors, citations and licenses are recorded on the dataset landing pages.
- ASSISTments system reference: Feng, M., Heffernan, N., & Koedinger, K. (2009). [Addressing the assessment challenge with an online system that tutors as it assesses](https://doi.org/10.1007/s11257-009-9063-7). *User Modeling and User-Adapted Interaction*, 19, 243–266.

The raw dataset has 525,534 rows, and the historical preprocessing consolidates records into 342,081 student–problem cases. The enriched corpus has 370 training, 66 validation and 64 test cases, with mutually disjoint student identifiers. Educational context and student responses are reconstructed representations rather than necessarily verbatim historical records. Educator reference agreement is not an independent measure of feedback quality or learning gains.

## Repository structure

```text
notebooks/           Final experimental notebooks (00–10)
scripts/             Input recovery, corpus verification, figure generation
provenance/          Source checksums, environment and notebook history
reference_results/   Selected aggregate historical outputs by notebook
figures/             Paper figures (PDF and PNG)
data/                Local source data (ignored by Git)
outputs/             Local original inputs (ignored by Git)
audit_outputs/       Generated audit results (ignored; created by notebook 00)
experimental_outputs/ Generated experimental results (ignored)
models/              Locally trained adapters and checkpoints (ignored)
```

## 1. Environment

The recorded experimental machine was Windows 10, Python 3.11.15, NVIDIA GeForce RTX 4060 Laptop GPU with 8 GiB VRAM, PyTorch 2.10.0 (CUDA 13.0 as reported by PyTorch), and the package versions in `provenance/recorded_package_versions.json`.

For the full GPU pipeline, an NVIDIA CUDA-capable GPU with adequate VRAM and disk space is required. The original 8 GiB card was sufficient under the recorded settings. Model downloads and checkpoint sizes require additional disk space. CPU-only use is supported for input preparation, notebooks 00–01, retrieval, and figure generation; notebook 04 and the later generation studies require CUDA in their provided configurations.

If using the existing experimental conda environment, activate it:

```bash
conda activate grounded-llm
```

For a fresh environment:

```bash
conda create -n grounded-llm python=3.11 -y
conda activate grounded-llm
```

Install a CUDA-enabled PyTorch build suitable for your driver and platform following the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). The historical PyTorch version is 2.10.0; CPU-only PyTorch is insufficient for full reproduction. Then install the recorded direct dependencies:

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name grounded-llm --display-name "Python (grounded-llm)"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The requirements file records observed direct package versions, not a full platform-independent lockfile; Jupyter-related dependencies were not pinned in the original metadata. Install into a fresh environment if altering package versions. The full GPU environment was not reinstalled or exercised when packaging this repository. Hugging Face model access is needed for first-time downloads. All subsequent inference uses the recorded model revisions. A Hugging Face token is optional for public downloads; never commit it.

A minimal CPU-only environment for steps 2–3 and rendering figures is described in `requirements-cpu.txt`. It uses the versions tested during packaging (not the historical GPU versions).

## 2. Recover the exact original inputs

Download and extract the two datasets listed above to a location outside the repository. From the repository root, execute (replace both example paths):

```bash
python scripts/prepare_inputs.py --raw "PATH/ASSISTments_2009_2010.csv" --figshare "PATH/extracted_figshare_folder"
```

The Figshare argument may also be a ZIP containing the downloaded files. The script finds the canonical CSV and all three original JSONL files, verifies their historical checksums, reproduces the original interaction consolidation and student-level split (two GroupShuffleSplit operations, seed 42), reconstructs the combined JSONL in canonical case order, and verifies all ten source input hashes. It stages inputs before installing them and refuses to overwrite a conflicting existing file. The input CSV must match the original study version, not a similarly named cleaned or deduplicated alternative.

Expected outputs:

```text
data/ASSISTments_2009_2010.csv
outputs/educator_enrichment_completed.csv
outputs/train_interactions.csv
outputs/validation_interactions.csv
outputs/test_interactions.csv
outputs/feedback_corpus.jsonl
outputs/feedback_corpus_summary.csv
outputs/feedback_train.jsonl
outputs/feedback_validation.jsonl
outputs/feedback_test.jsonl
```

The combined corpus and interaction files are recovered from the public source files rather than redistributed. The small aggregate corpus summary is preserved in `provenance/`. The script does not generate or change educator feedback.

## 3. Run the notebooks

Open JupyterLab from the repository root:

```bash
jupyter lab
```

Select the grounded-llm kernel. Run notebooks in numerical order, in their own kernels if appropriate. Restart the kernel between model-heavy notebooks to release GPU memory. They detect the repository root when run from the root or the notebooks directory; otherwise set PROJECT_ROOT as instructed.

| Notebook | Purpose | Relative cost |
|---|---|---|
| 00 | Audit source and enriched corpus | CPU, short |
| 01 | Construct four scenarios and nine controls | CPU, short |
| 02 | Frequency, skill, semantic and TF-IDF retrieval | CPU, short; first embedding download may take longer |
| 03 | Zero-shot Qwen generation | GPU, long; first download may take longer |
| 04 | Supervised LoRA training | GPU, long |
| 05 | LoRA generation | GPU, long |
| 06 | Automatic metrics and matched comparisons | CPU/GPU, several minutes |
| 07 | Educator reference evidence and traceability | CPU, short |
| 08 | Metric disagreement and corrected summaries | CPU, several minutes |
| 09 | Pedagogical context factorial ablation | GPU, very long |
| 10 | Generation budget, concision and repeatability | GPU, very long |

After notebook 01, execute:

```bash
python scripts/verify_corpus.py
```

This checks the 39 regenerated JSONL partition files and the historical case membership against their original checksums, allowing only CRLF/LF differences in the serialized files. A native manifest's hash can differ across operating systems because the original manifest used Windows separators and line endings. All downstream notebooks must consume the same locally generated manifest. Do not copy historical configuration files into the active output directories or mix old and fresh runs; these contain dependencies on the historical hashes. Notebook 01's optional historical comparison may warn when no previous local experiment exists; the independent verification script performs the historical comparison in a fresh clone.

Notebook **04 intentionally defaults to running S1 only** for a safe first training run. After S1 completes, replace the assignment to RUN_SCENARIOS with the following list and rerun notebook 04 (completed matching runs are skipped):

```python
RUN_SCENARIOS = [
    "S1_original", "S2_nan_filtered", "S3_problem_disjoint",
    "S4_reference_disjoint", "S4_reference_disjoint_control_42",
    "S4_reference_disjoint_control_43", "S4_reference_disjoint_control_44",
]
```

Notebook 05 requires all seven trained adapters. Notebook 02 has an optional lexical-only smoke test setting RUN_EMBEDDINGS=False, but the full study requires RUN_EMBEDDINGS=True. The notebook release pins the three recorded model revisions; no training hyperparameters or metrics were changed.

Recorded historical generation/training times on the RTX 4060 are approximately 13 minutes for the seven LoRA training runs, 16 minutes for new LoRA generations, 44 minutes for the new context-ablation generations, and 23 minutes for the new generation-budget experiments. Notebook 03 reported about 8 minutes of unique generation time, plus model load and other session overhead (approximately 26 minutes in that historical session). Allow multiple hours for the full study, including downloads, evaluation, and any reruns. These are observed times, not performance guarantees.

## 4. Historical results and paper figures (no GPU required)

The `reference_results/` folder contains selected original aggregate tables and run configurations from the executed notebooks, not live execution outputs. No raw predictions, pretrained model weights, optimizer state, caches, educator review backups, or large downloaded datasets are committed. The historical results are suitable for independently inspecting the reported aggregate values; regenerating all individual predictions requires running the pipeline.

Use notebook 08's **corrected** tables for the final primary comparative results rather than the preliminary notebook 06 tables. The two paper figures are generated from the archived notebook 08 and 09 summaries:

```bash
python scripts/generate_results_figures.py --metrics reference_results/08_metric_disagreement/corrected_metric_summary.csv --ablation reference_results/09_context_ablation/ablation_metric_summary.csv --output-dir figures
```

For regenerated results, omit the two explicit file arguments and use `--project-root . --output-dir figures` after completing notebooks 08 and 09.

The repository includes the rendered PDF and PNG figures. Results can differ across hardware, CUDA, package versions and numerical kernels; the historical aggregate snapshots retain the reference measurements for comparison. The automatic metrics and numeric screening heuristics do not establish pedagogical correctness, answer disclosure, or learning outcomes.

## 5. Verification performed for this package

- All eleven notebooks were checked for valid JSON and compilable code cells; saved execution outputs were cleared.
- The input recovery script was run against the source copies used by the study: all ten historical source file hashes matched.
- Notebooks 00 and 01 were executed in a CPU environment; all 39 derived JSONL files and all scenario membership entries matched their historical contents after line-ending normalization.
- Notebook 02 was run in lexical-only smoke-test mode. This does not validate the semantic retrieval model.
- Both paper figures were regenerated directly from the archived summary tables.
- Full GPU inference, fine-tuning and notebooks 06–10 were not rerun during packaging. Historical results are retained from the author's completed experiments. Exact prediction equality and exact GPU runtime are not guaranteed.

See `provenance/VALIDATION.md` for further details.

## Citation, rights and reuse

Please cite the associated manuscript when its bibliographic record becomes available, and cite both dataset DOIs as appropriate. See `CITATION.md`.

The dataset licenses are separate from the software. The source IEEE DataPort license was identified by the depositor as CC BY 4.0, and the Figshare dataset's license is stated on its own landing page. Attribution and privacy obligations remain applicable. Do not attempt to identify students or use these retrospective cases for individual learner decisions.

The original software in this repository (notebooks and scripts) is available under the [MIT License](LICENSE). The MIT license does not relicense third-party datasets, pretrained models or research data. Consult the linked dataset records for their separate terms of reuse.
