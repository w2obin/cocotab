# CoCoTab — Method Code

Code for **CoCoTab**: Learning Column Correlations from Semantic and Statistic
Cues for Tabular Foundation Model Fine-Tuning. Fine-tunes a TabICL v2 backbone
with (a) an adaptive column-structure mask, (b) an LLM-hypergraph consensus
prior over columns, and (c) a consensus-gated structure loss.

This archive contains **source code only**. It does **not** contain datasets,
checkpoints, prior `.pt` tensors, inference shards, the paper `.tex`, or figures.

## Layout

```
cocotab-code/
  pyproject.toml          # tabicl package install spec
  LICENSE, CHANGES.md
  README_tabicl.md        # upstream tabicl README (for reference)
  src/tabicl/             # the tabicl package (TabICL v2 backbone + our edits)
                          #   our edit: src/tabicl/_model/masked_interaction.py
                          #     adds mask_backend {flex,eager}, one/direct mask,
                          #     eager SDPA path (torch 2.10 vmap workaround)
  scripts/                # tabicl-ppu/scripts — training & inference entry points
                          #   finetune_struct.py    struct-loss FT (talent/tabarena/insurance)
                          #   infer_bx.py           sharded inference
                          #   finetune_bx.py        insurance preset FT
                          #   build_prior.py        LLM-consensus prior builder
                          #   struct_loss.py        ConsensusGatedStructLoss
                          #   train_stage{1,2,3}.sh
  harness/                # experiment harness (git: cocotab_harness)
                          #   datasets.py            unified 3-family loader
                          #   methods/tabiclv2.py     CoCoTab dispatch + struct mask
                          #   methods/tabpfnv3.py     TabPNv3 wrappers
                          #   run_table46.py         Table 4/6 (robustness/efficiency)
                          #   extract_paper_tables.py
                          #   cocotab_tune.py        per-dataset HP tuning
                          #   scripts/run_ablation_bx.py   Table 5 ablation driver
                          #   scripts/run_fig6_sensitivity.py  Fig 6 d_m/lambda sweep
                          #   scripts/build_pearson_prior.py / build_llm_prior.py
                          #   scripts/collect_tab5.py / plot_fig6_barline.py
                          #   scripts/finetune_struct_native.py
  priors_build/           # LLM column-structure grouping (consensus prior source)
                          #   prompts.py, schema_grouping_runner.py,
                          #   stat_grouping_runner.py, run_prior_experiment.py
```

## Dependencies

- Python 3.9+
- torch (developed on 2.10), numpy, scikit-learn, pandas
- the `tabicl` package — provided here under `src/` (install with `pip install -e .`
  from the repo root, or add `src/` to `PYTHONPATH`)

## Running conventions

Two packages are used via PYTHONPATH:

```bash
# tabicl backbone + train/infer entry scripts
export PYTHONPATH=/path/to/cocotab-code/src:/path/to/cocotab-code/scripts
# harness (experiments)
export PYTHONPATH=/path/to/cocotab-code/harness:$PYTHONPATH
```

Minimal CoCoTab fine-tune + inference (insurance example):

```bash
# 1. build a consensus prior from an LLM column grouping (see priors_build/)
python scripts/build_prior.py --talent_name <name> --output bx_<name>.pt ...

# 2. struct-loss fine-tune (row-mode, adaptive mask add_raw, lambda=0.003)
python scripts/finetune_struct.py --dataset <ds> --mode row \
  --epochs 60 --prior_path bx_<ds>.pt --lambda_max 0.003 \
  --mask_type add_raw --mask_embed_dim 32 \
  --ckpt <tabicl-classifier-v2.ckpt> --output_dir ./out

# 3. sharded inference
python scripts/infer_bx.py --dataset <ds> --ckpt ./out/best.ckpt \
  --output_dir ./out --n_estimators 4 --chunk_size 50000
```

## Notes

- Backbones/checkpoints (`tabicl-classifier-v2-*.ckpt`) and dataset CSVs are
  **not** included; obtain the TabICL v2 checkpoint from the tabicl release.
- The struct loss is only active when the prior `.pt` columns align with the
  loader's column count (e.g. 632 for bx_changqi). A mismatch silently zeros
  the struct loss — rebuild the prior with `build_prior.py` if columns change.
- `finetune_struct_native.py` (native episode-loop trainer) is bundled but has
  known issues on torch 2.10 (vmap device); the recommended path is the
  `FinetunedTabICLClassifier.fit`-based trainer in `finetune_struct.py`.
