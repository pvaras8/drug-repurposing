<div align="center">
  <div>&nbsp;</div>
  <img src="docs/boltz2_title.png" width="300"/>
  <img src="https://model-gateway.boltz.bio/a.png?x-pxid=bce1627f-f326-4bff-8a97-45c6c3bc929d" />

[Boltz-1](https://doi.org/10.1101/2024.11.19.624167) | [Boltz-2](https://bit.ly/boltz2-pdf) |
[Slack](https://join.slack.com/t/boltz-community/shared_invite/zt-3751cpmn6-kDLgLcQFMOPeUdFIJd4oqQ) <br> <br>
</div>



![](docs/boltz1_pred_figure.png)


## Introduction

Boltz is a family of models for biomolecular interaction prediction. Boltz-1 was the first fully open source model to approach AlphaFold3 accuracy. Our latest work Boltz-2 is a new biomolecular foundation model that goes beyond AlphaFold3 and Boltz-1 by jointly modeling complex structures and binding affinities, a critical component towards accurate molecular design. Boltz-2 is the first deep learning model to approach the accuracy of physics-based free-energy perturbation (FEP) methods, while running 1000x faster — making accurate in silico screening practical for early-stage drug discovery.

All the code and weights are provided under MIT license, making them freely available for both academic and commercial uses. For more information about the model, see the [Boltz-1](https://doi.org/10.1101/2024.11.19.624167) and [Boltz-2](https://bit.ly/boltz2-pdf) technical reports. To discuss updates, tools and applications join our [Slack channel](https://join.slack.com/t/boltz-community/shared_invite/zt-34qg8uink-V1LGdRRUf3avAUVaRvv93w).

## Installation

> Note: we recommend installing boltz in a fresh python environment

Install boltz with PyPI (recommended):

```
pip install boltz -U
```

or directly from GitHub for daily updates:

```
git clone https://github.com/jwohlwend/boltz.git
cd boltz; pip install -e .
```

## Inference

You can run inference using Boltz with:

```
boltz predict input_path --use_msa_server
```

`input_path` should point to a YAML file, or a directory of YAML files for batched processing, describing the biomolecules you want to model and the properties you want to predict (e.g. affinity). To see all available options: `boltz predict --help` and for more information on these input formats, see our [prediction instructions](docs/prediction.md). By default, the `boltz` command will run the latest version of the model.

### Binding Affinity Prediction
There are two main predictions in the affinity output: `affinity_pred_value` and `affinity_probability_binary`. They are trained on largely different datasets, with different supervisions, and should be used in different contexts. The `affinity_probability_binary` field should be used to detect binders from decoys, for example in a hit-discovery stage. It's value ranges from 0 to 1 and represents the predicted probability that the ligand is a binder. The `affinity_pred_value` aims to measure the specific affinity of different binders and how this changes with small modifications of the molecule. This should be used in ligand optimization stages such as hit-to-lead and lead-optimization. It reports a binding affinity value as `log(IC50)`, derived from an `IC50` measured in `μM`. More details on how to run affinity predictions and parse the output can be found in our [prediction instructions](docs/prediction.md).


## Evaluation

⚠️ **Coming soon: updated evaluation code for Boltz-2!**

To encourage reproducibility and facilitate comparison with other models, on top of the existing Boltz-1 evaluation pipeline, we will soon provide the evaluation scripts and structural predictions for Boltz-2, Boltz-1, Chai-1 and AlphaFold3 on our test benchmark dataset, and our affinity predictions on the FEP+ benchamark, CASP16 and our MF-PCBA test set.

![Affinity test sets evaluations](docs/pearson_plot.png)
![Test set evaluations](docs/plot_test_boltz2.png)


## Training

⚠️ **Coming soon: updated training code for Boltz-2!**

If you're interested in retraining the model, currently for Boltz-1 but soon for Boltz-2, see our [training instructions](docs/training.md).


## Contributing

We welcome external contributions and are eager to engage with the community. Connect with us on our [Slack channel](https://join.slack.com/t/boltz-community/shared_invite/zt-34qg8uink-V1LGdRRUf3avAUVaRvv93w) to discuss advancements, share insights, and foster collaboration around Boltz-2.

Boltz also runs on Tenstorrent hardware thanks to a [fork](https://github.com/moritztng/tt-boltz) by Moritz Thüning.

## License

Our model and code are released under MIT License, and can be freely used for both academic and commercial purposes.


## Cite

If you use this code or the models in your research, please cite the following papers:

```bibtex
@article{passaro2025boltz2,
  author = {Passaro, Saro and Corso, Gabriele and Wohlwend, Jeremy and Reveiz, Mateo and Thaler, Stephan and Somnath, Vignesh Ram and Getz, Noah and Portnoi, Tally and Roy, Julien and Stark, Hannes and Kwabi-Addo, David and Beaini, Dominique and Jaakkola, Tommi and Barzilay, Regina},
  title = {Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction},
  year = {2025},
  doi = {},
  journal = {}
}

@article{wohlwend2024boltz1,
  author = {Wohlwend, Jeremy and Corso, Gabriele and Passaro, Saro and Getz, Noah and Reveiz, Mateo and Leidal, Ken and Swiderski, Wojtek and Atkinson, Liam and Portnoi, Tally and Chinn, Itamar and Silterra, Jacob and Jaakkola, Tommi and Barzilay, Regina},
  title = {Boltz-1: Democratizing Biomolecular Interaction Modeling},
  year = {2024},
  doi = {10.1101/2024.11.19.624167},
  journal = {bioRxiv}
}
```

In addition if you use the automatic MSA generation, please cite:

```bibtex
@article{mirdita2022colabfold,
  title={ColabFold: making protein folding accessible to all},
  author={Mirdita, Milot and Sch{\"u}tze, Konstantin and Moriwaki, Yoshitaka and Heo, Lim and Ovchinnikov, Sergey and Steinegger, Martin},
  journal={Nature methods},
  year={2022},
}
```

### Ranking protocol (one or two targets)

The final `output/final_results.csv` contains every evaluated molecule; filtered and failed molecules remain in the file with an empty `final_rank`. `output/selected_candidates.csv` contains only completed candidates with valid `final_rank` and `final_score`, in the same ranking order. With Boltz disabled it is therefore a valid header-only file. Single- and two-target workflows use the same export semantics and no additional filter or ranking is applied.

`vina_score` is the original AutoDock Vina predicted binding energy in kcal/mol and is never replaced; lower (more negative) is better. When the configured pose/fingerprint SVR is enabled, `svr_score` is its `predicted_affinity_kcal_mol` output and lower is better. `selection_score` records the homogeneous score actually used for the pre-Boltz quantile and `selection_score_method` is `vina` or `svr`. Molecules without a finite SVR prediction remain in final and diagnostic outputs with their Vina result, but are excluded from the SVR quantile, rank, and Boltz-2 stages. The run stops if the predictor process fails or no valid SVR prediction exists; Vina scores are never substituted into an SVR selection pool. `svr_diagnostics.csv` reports coverage and exclusions, and predictor stdout and stderr are retained even after a successful process exit. A fully successful SVR run selects the same candidates as the former implementation that temporarily placed SVR values in `vina_score`.

Vina's favorable quartile is computed independently for each target (lower Vina energies are better). For two targets a molecule must pass both quartiles before Boltz runs once per target. A Boltz result passes when affinity prediction `A < 0` and binder probability `B >= 0.45`. The score per target is `S = B * (6 - A)`; with two targets `final_score = sqrt(S1 * S2)`. Higher scores rank first. For an ideal probability gate of 0.50, filter the CSV by the probability columns.

All input columns are carried into scientific results by molecule ID, never row position. Computed fields win name collisions; the input value is retained as `input__<column>`. One result row represents one evaluated candidate, so one-to-many commercial provenance remains in the upstream comparison table rather than duplicating evaluation rows.

### Checkpoint compatibility

Each new run records an atomic `.checkpoints/experiment_manifest.json` containing the input content hash and molecule-ID/structure pairs, receptor hashes, pocket geometry, effective Vina/SVR/Boltz/MSA settings, relevant model-file hashes, software versions, and repository commit. Checkpoints are reused only when this identity matches exactly, so an interrupted new experiment can resume when every recorded compatibility field still agrees.

Historical run directories created before this manifest remain readable and completely unchanged: their final CSV files and other results are unaffected, and their checkpoint files are neither deleted nor modified. Attempting to resume such a run through the updated pipeline stops before loading its legacy checkpoints and asks for a new `--run-id`. This is intentionally conservative because the old files do not prove which inputs, receptor, pocket, model, or effective configuration produced them.

Safe legacy options are therefore: keep the historical run as an immutable result and start a verified new run; or, if resumption is scientifically necessary, first perform an explicit offline audit of the original inputs and configuration and then create a user-reviewed manifest or import only independently verified stage results. No automatic migration is implemented. Merely adding a manifest based on today's command line would be unsafe because it could attest to metadata that did not produce the checkpoint.

### GPU allocation

`boltz_gpu_ids` are logical indices within `CUDA_VISIBLE_DEVICES` when a scheduler supplies it. They are mapped only to devices allocated to the job, and each Boltz child sees one device as logical CUDA device 0. The bundled default requests four GPUs and preserves the existing deterministic round-robin molecular sharding. If a job exposes only one, two, or three devices, the request is clipped to that authorized allocation and the requested and effective configurations are logged. Explicit `boltz_num_gpus` values from 1 through 4 are supported. A GPU-required Boltz run fails when `CUDA_VISIBLE_DEVICES` is explicitly empty; CPU-only stages remain usable. Without scheduler visibility, configured host IDs are retained for standalone execution. Numeric SGE `CUDA_VISIBLE_DEVICES` values are handled locally, but Mirmidon's exact queue/export convention, UUID-form device identifiers, and GPU memory reporting still require an HPC smoke test.

For two targets, create a JSON file like this and pass it with `--targets-json targets.json --run-boltz`:

```json
[
  {"name": "target_a", "receptor_pdbqt": "/path/to/a.pdbqt", "receptor_pdb": "/path/to/a.pdb", "box_center": [0, 0, 0], "box_size": [20, 20, 20]},
  {"name": "target_b", "receptor_pdbqt": "/path/to/b.pdbqt", "receptor_pdb": "/path/to/b.pdb", "box_center": [1, 2, 3], "box_size": [20, 20, 20]}
]
```

For one target, use the existing `--receptor-ready-pdbqt`, `--receptor-pdb`, `--pocket-center`, and `--pocket-size` options. By default, every molecule selected by the configured affinity quantile is sent to Boltz; there is no additional molecule-count cap. For two targets, every molecule in the favorable-quartile intersection is likewise retained and ordered by the sum of its docking ranks. `--boltz-max-molecules` remains available when a researcher explicitly wants a positive limit for a test or experiment. In JSON configuration, an omitted `boltz_max_molecules` or an explicit `null` both mean unlimited.

### Persistent Boltz MSA cache

The pipeline defaults to `--boltz-msa-mode empty`, preserving previous experiments. `auto` extracts every unique protein sequence from the generated Boltz templates, downloads its ColabFold MSA once before GPU workers start, validates the A3M query, and stores it permanently under `<runs-root>/.boltz_msa_cache`. Each ligand YAML then references that same absolute A3M path; prediction commands do not use `--use_msa_server`. A sequence and its generation parameters identify the cache entry, so a shared LUSTRE cache can be reused across runs and projects. Logs report `msa_source=downloaded` or `reused` and separate MSA time from Boltz's preprocessing, structure, and affinity timing markers.

MSA-enabled and empty-MSA checkpoints, logs, and Boltz outputs are namespaced independently. A failed or mismatched MSA stops Boltz instead of falling back to single-sequence mode. Cleaning a run directory does not remove a cache located outside it.

### Direct Boltz-only evaluation

`run_boltz_only.py` evaluates every non-empty `SMILES`/`smiles` row directly
with the existing parallel Boltz-2 integration. It does not invoke MolecularFilters,
ligand preparation, Vina, SVR, or affinity quantiles. The usual single-target
protocol (`affinity < 0`, binder probability at least `0.45`) is used only to
populate `passes_usual_protocol`, `final_score`, and `final_rank`; failed and
non-passing molecules remain in
`runs/<run-id>/output/boltz_only_results.csv`.

The command preserves molecule IDs and generates row IDs when they are absent.
Each run records an immutable input/template/configuration manifest. Repeating
the identical command resumes it: completed results are retained, failed or
missing results are retried, and the final CSV is replaced atomically. If a
scientific input changes, execution stops and requires a new run ID. The source
template is never modified.

For target verification, provide the prepared receptor and expected pocket
center. The launcher checks that the template sequence matches the receptor and
that its pocket contacts equal those regenerated using the stated center and
`--pocket-radius` (default `8.0`, matching the pipeline template builder). It
also verifies the ligand, pocket binder, and affinity property. The template's
MSA value is replaced only in the wrapper's in-memory copy.

Automatically generated affinity templates map each complete receptor identity
`(chain, resseq, insertion_code)` to its 1-based position in the YAML sequence.
Pocket constraints use that YAML position, not the original PDB residue number.
An adjacent `<template>.residue_mapping.json` records the complete mapping,
geometric distances, selected contacts, receptor hash, and exact-match
validation. Boltz result directories are namespaced by template content hash,
preventing corrected templates from reusing predictions made with older
numbering.

Independent 5AAN evaluation:

```bash
cd /LUSTRE/users/pvaras/drug-repurposing
conda run -n boltz2 python run_boltz_only.py \
  --input-csv '/LUSTRE/users/pvaras/DrugDiscoveryPipeline/input_csvs/molecule_triage_results7 (NCS1-Leu89-row_00002).csv' \
  --template /LUSTRE/users/pvaras/drug-repurposing/examples/5AAN_affinity_corrected.yaml \
  --receptor-pdbqt /LUSTRE/users/pvaras/PockLigGPT_official/pdbqts/5AAN_receptor_prepared.pdbqt \
  --pocket-center=-6.574,-11.344,19.492 \
  --msa-mode auto \
  --msa-cache-dir /LUSTRE/users/pvaras/boltz_msa_cache \
  --boltz-conda-env boltz2 \
  --runs-root /LUSTRE/users/pvaras/DrugDiscoveryPipeline/runs \
  --run-id 5aan_boltz_only_002
```

The launcher uses up to four scheduler-visible GPUs by default. Use
`--num-gpus N` to request fewer, or `--gpu-ids 0,1` for an explicit subset.
Add `--validate-only` to perform the input/template/receptor/pocket checks and
exit before GPU discovery, run-directory creation, MSA preparation, or Boltz.

After a corrected-template DYRK1A run completes, compare it with the historical
predictions without dropping failed or non-passing molecules:

```bash
python scripts/compare_boltz_corrected.py \
  --old-csv /path/to/dyrk1a_final_ranked_protocol.csv \
  --new-csv runs/dyrk1a_boltz_only_corrected_001/output/boltz_only_results.csv \
  --output-csv runs/dyrk1a_boltz_only_corrected_001/output/dyrk1a_boltz_comparison.csv \
  --summary-json runs/dyrk1a_boltz_only_corrected_001/output/dyrk1a_boltz_comparison_summary.json
```

The JSON reports Pearson, Spearman, MAE, and RMSE independently for affinity
and binder probability, plus completed and protocol-passing counts. The CSV
keeps the original fields and adds corrected values, errors, deltas, and rank
changes.

Small Mirmidon test (replace receptor and CSV paths as needed):

```bash
conda activate boltz2
cd /LUSTRE/users/pvaras/drug-repurposing
python run_docking.py \
  --input-csv input_csvs/drugbank_smiles_con_id.csv \
  --receptor-ready-pdbqt /LUSTRE/users/pvaras/targets/DYRK1A.pdbqt \
  --receptor-pdb /LUSTRE/users/pvaras/targets/DYRK1A.pdb \
  --run-id dyrk1a_msa_smoke --limit 2 --run-boltz --no-prompt \
  --boltz-conda-env boltz2 --boltz-msa-mode auto \
  --boltz-msa-cache-dir /LUSTRE/users/pvaras/boltz_msa_cache
```

Run the same command again (or use a new `--run-id`) to verify `msa_source=reused` in `runs/<run-id>/logs/*/boltz_worker_*.log`. Full pipeline:

```bash
python run_docking.py \
  --input-csv input_csvs/drugbank_smiles_con_id.csv \
  --receptor-ready-pdbqt /LUSTRE/users/pvaras/targets/DYRK1A.pdbqt \
  --receptor-pdb /LUSTRE/users/pvaras/targets/DYRK1A.pdb \
  --run-id dyrk1a_msa_full --run-boltz --no-prompt \
  --boltz-conda-env boltz2 --boltz-msa-mode auto \
  --boltz-msa-cache-dir /LUSTRE/users/pvaras/boltz_msa_cache
```

For a supplied MSA use `--boltz-msa-mode local --boltz-msa-path /path/to/query.a3m`. For multiple distinct target sequences, `--boltz-msa-path` may be a directory containing `<cache-key>.a3m`; `auto` is normally simpler.
