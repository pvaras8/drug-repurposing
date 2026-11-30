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

The final `output/final_results.csv` contains only ranked molecules that pass the protocol; filtered and failed molecules remain in the same file with an empty `final_rank`. Vina's favorable quartile is computed independently for each target (lower Vina energies are better). For two targets a molecule must pass both quartiles before Boltz runs once per target. A Boltz result passes when affinity prediction `A < 0` and binder probability `B >= 0.45`. The score per target is `S = B * (6 - A)`; with two targets `final_score = sqrt(S1 * S2)`. Higher scores rank first. For an ideal probability gate of 0.50, filter the CSV by the probability columns.

For two targets, create a JSON file like this and pass it with `--targets-json targets.json --run-boltz`:

```json
[
  {"name": "target_a", "receptor_pdbqt": "/path/to/a.pdbqt", "receptor_pdb": "/path/to/a.pdb", "box_center": [0, 0, 0], "box_size": [20, 20, 20]},
  {"name": "target_b", "receptor_pdbqt": "/path/to/b.pdbqt", "receptor_pdb": "/path/to/b.pdb", "box_center": [1, 2, 3], "box_size": [20, 20, 20]}
]
```

For one target, use the existing `--receptor-ready-pdbqt`, `--receptor-pdb`, `--pocket-center`, and `--pocket-size` options. The pipeline sends at most 70 molecules to Boltz by default. For two targets it first intersects the two favorable quartiles, then selects up to 70 from that intersection using the sum of their docking ranks across both targets. `--boltz-max-molecules` changes this limit.

### Persistent Boltz MSA cache

The pipeline defaults to `--boltz-msa-mode empty`, preserving previous experiments. `auto` extracts every unique protein sequence from the generated Boltz templates, downloads its ColabFold MSA once before GPU workers start, validates the A3M query, and stores it permanently under `<runs-root>/.boltz_msa_cache`. Each ligand YAML then references that same absolute A3M path; prediction commands do not use `--use_msa_server`. A sequence and its generation parameters identify the cache entry, so a shared LUSTRE cache can be reused across runs and projects. Logs report `msa_source=downloaded` or `reused` and separate MSA time from Boltz's preprocessing, structure, and affinity timing markers.

MSA-enabled and empty-MSA checkpoints, logs, and Boltz outputs are namespaced independently. A failed or mismatched MSA stops Boltz instead of falling back to single-sequence mode. Cleaning a run directory does not remove a cache located outside it.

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
