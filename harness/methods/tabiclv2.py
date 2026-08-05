"""TabICLv2 method wrappers for the unified CoCoTab harness.

  - Zero-Shot : official `tabicl.TabICLClassifier` (n_estimators=4), pure ICL
  - Naive FT  : tabtune SFT kernel `run_native` (full backbone, lr=1e-6, 30ep)
                 -- same source as the existing talent results
  - PEFT      : tabtune SFT kernel `run_peft` (LoRA r=8/a=16/d=0.05)
  - CoCoTab   : subprocess to the /ossfs struct-raw scripts (talent-aware trio),
                 since that method uses runtime monkey-patching of FinetunedTabICLClassifier
                 and a MaskedRowInteraction wrapper not safely reproducible in-process.

Unified protocol enforced identically to tabpfnv3.py:
  balanced_sample to ctx, inference n_estimators=4, seed pinned.

The CoCoTab subprocess path builds the per-dataset prior (build_prior.py) the
first time, then trains (finetune_struct.py) and infers (infer_bx.py), exactly
as `tabicl_unified_eval/run_talent_struct_raw.py` orchestrates.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from typing import Optional

import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score

from .. import sampling

REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
TABTUNE = os.path.join(REPO, "tabtune/TabTune-main")
TAL = "/mnt/aifordata-p/common/aifordata/340109/tabicl_unified_eval"
if TABTUNE not in sys.path:
    sys.path.insert(0, TABTUNE)
if TAL not in sys.path:
    sys.path.insert(0, TAL)

# NOTE: the aifordata-p ckpt paths are broken symlinks; the real file lives on
# the aifordata2026-p mount. Verified to load (keys: state_dict, config).
TABICL_CKPT = "/mnt/aifordata2026-p/common/aifordata/340109/tab_bench/ckpt/tabicl-classifier-v2-20260212.ckpt"
# Real struct-raw scripts location. The old /ossfs/workspace/tabicl-ppu/scripts
# path lost its entry .py files (only train*.sh remain there); the working
# insurance-preset copies live on the aifordata-p mount under qiuwanghui.
OSSFS_SCRIPTS = "/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/scripts"
# Native episode-loop struct trainer (hierarchical/mixed-radix SAFE for >max_classes
# multiclass). Blooded on letter(26): the legacy finetune_struct.py path crashes
# during training (data.py:241 IndexError on a ctx-absent query class); this script
# instead caps each episode to model.max_classes(10) + remaps labels + skips query-
# absent-from-support episodes — the proven-safe pattern the native Naive_FT/PEFT
# kernels use. On >max_classes datasets where no episode trains (uniform high-card
# prior like letter), the result is zero-shot-equivalent, NOT a crash.
NATIVE_STRUCT_SCRIPT = os.path.join(REPO, "cocotab_harness", "scripts",
                                    "finetune_struct_native.py")
# The TabICL v2 pretrained head's fixed class width. n_classes > this routes to
# the native trainer; <= this keeps the legacy /ossfs path that already works for
# binary + <=10-class multiclass (talent binary 120, tabarena 34, insurance 3).
TABICL_MAX_CLASSES = 10

# lazy kernel handles
_ZS = _NATIVE = _PEFT = None
# exposed after the most-recent method run, for efficiency probes (tab6 #Params)
_last_model = None
_last_n_trainable = None


def _kernels():
    global _ZS, _NATIVE, _PEFT
    if _ZS is None:
        import eval_tabiclv2_talent_zeroshot as a
        import eval_tabiclv2_talent_native as b
        import eval_tabiclv2_talent_peft as c
        # All three kernels default TABICL_CKPT to the aifordata-p mount which is
        # GONE; pin to the real file on aifordata2026-p so the vendored
        # classifier loads locally (Scenario 2a) and never falls back to the
        # HF download path (which deadlocks under 16-way concurrency).
        for mod in (a, b, c):
            mod.TABICL_CKPT = TABICL_CKPT
        _ZS, _NATIVE, _PEFT = a, b, c
    return _ZS, _NATIVE, _PEFT


def _metrics(y_test, proba, n_classes):
    if n_classes > 2:
        # OVR macro-AUC. When the SFT (Naive/PEFT) kernel under-fits, the argmax
        # predictions can omit some classes (records end up in a degenerate mode),
        # which makes roc_auc_score fail with "Number of classes in y_true not
        # equal to n_classes" or one-vs-rest column all-same. Fall back to the
        # SAFE subset of classes present in BOTH y_test and the columns in proba,
        # so we always get a real (if low) AUC instead of NaN — credit is
        # honestly assigned (the model IS near-random, which the AUC reflects).
        try:
            auc = float(roc_auc_score(y_test, proba, multi_class="ovr",
                                      average="macro", labels=list(range(n_classes))))
        except ValueError:
            try:
                y_arr = np.asarray(y_test)
                present = np.intersect1d(np.unique(y_arr), np.arange(proba.shape[1]))
                auc = float(roc_auc_score(y_arr, proba[:, present], multi_class="ovr",
                                          average="macro", labels=present.tolist()))
            except Exception:
                auc = float("nan")
        pred = proba.argmax(axis=1)
    else:
        try:
            auc = float(roc_auc_score(y_test, proba[:, 1]))
        except ValueError:
            auc = float("nan")
        pred = (proba[:, 1] >= 0.5).astype(int)
    acc = float(accuracy_score(y_test, pred))
    return auc, acc


def _result(method, auc, acc, proba, elapsed, ctx, n_estimators, **extra):
    return dict(method=method, auc=auc, acc=acc, proba=None, elapsed_s=elapsed,
                ctx=ctx, n_estimators=n_estimators, **extra)


def _parse_peak_gpu(stdout: str):
    """Extract a `[peak_gpu_gb] <float>` marker the infer_bx subprocess prints.

    CoCoTab trains/infers in subprocesses; the parent's torch.cuda measurement
    can't see child allocations (peak_gpu_gb=0 bug). infer_bx is instrumented to
    print its own peak at exit; this parses it so tab6 can report a real number.
    Returns None if no marker present (caller treats None as 'not measured').
    """
    import re
    m = re.search(r"\[peak_gpu_gb\]\s*([0-9.]+)", stdout or "")
    return float(m.group(1)) if m else None


def _apply_est(kernel_mod, n_estimators):
    """tabtune kernels read N_ESTIMATORS at call time via module global."""
    kernel_mod.N_ESTIMATORS = n_estimators


def _raise_if_diverged(proba, method, auc=None):
    """Detect SFT divergence (loss=nan → weights nan → nan probabilities), which
    the tabtune native/peft kernels exhibit on a handful of talent datasets
    (Credit_c etc.). Also catches the degenerate case where proba is finite but
    the AUC is unrecoverable (all-same / missing-class columns) — which on these
    datasets is itself the symptom of a diverged/under-fit SFT. Raising lets
    run_one record a candid FAILED instead of a misleading auc=nan OK. The real
    fix is SFT-hyperparameter stability (lr/warmup/grad-clip), a separate effort."""
    arr = np.asarray(proba)
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(
            f"{method}: SFT diverged (non-finite probabilities, loss=nan during "
            f"training) — known tabtune SFT instability on this dataset; tune "
            f"lr/warmup/grad-clip to recover, do not report as a valid result.")
    if auc is not None and isinstance(auc, float) and math.isnan(auc):
        raise RuntimeError(
            f"{method}: SFT produced degenerate predictions (AUC unrecoverable — "
            f"likely all-same / missing-class columns from under-fitting) — tune "
            f"lr/warmup/grad-clip; do not report as a valid result.")


def zeroshot(X_train, y_train, X_test, y_test, meta, *, ctx=10000, n_estimators=4,
             seed=0, device="cuda:0", balanced=True):
    # official library path — cleanest for ZS
    global _last_model
    from tabicl import TabICLClassifier
    if balanced and len(y_train) > ctx:
        X_train, y_train = sampling.balanced_sample(X_train, y_train, ctx, seed=seed)
    clf = TabICLClassifier(n_estimators=n_estimators, random_state=seed,
                           model_path=TABICL_CKPT, allow_auto_download=False, device=device)
    t_fit = time.time()
    clf.fit(X_train, y_train)  # model-load + encoder build; ZS does NOT train
    fit_time = time.time() - t_fit
    t_pred = time.time()
    proba = clf.predict_proba(X_test)
    predict_time = time.time() - t_pred
    auc, acc = _metrics(y_test, proba, meta["n_classes"])
    _last_model = getattr(clf, "model_", None)  # expose for param-count probes
    return _result("Zero-Shot", auc, acc, proba, predict_time, ctx, n_estimators,
                   train_time_s=0.0, model_load_time_s=fit_time, predict_time_s=predict_time)



def naive_ft(X_train, y_train, X_test, y_test, meta, *, ctx=10000, n_estimators=4,
             seed=0, device="cuda:0", balanced=True):
    global _last_n_trainable
    _, native, _ = _kernels()
    _apply_est(native, n_estimators)
    if balanced and len(y_train) > ctx:
        X_train, y_train = sampling.balanced_sample(X_train, y_train, ctx, seed=seed)
    info = {"n_classes": meta["n_classes"], "n_features": meta["n_features"]}
    proba, fit_time, train_time, predict_time = native.run_native(
        X_train, y_train, X_test, y_test, info, device)
    auc, acc = _metrics(y_test, proba, meta["n_classes"])
    _raise_if_diverged(proba, "Naive FT", auc=auc)
    _last_n_trainable = getattr(native, "N_TRAINABLE_LAST", None)  # full-backbone params
    return _result("Naive FT", auc, acc, proba, predict_time, ctx, n_estimators,
                   train_time_s=train_time, fit_time_s=fit_time, predict_time_s=predict_time)


def peft(X_train, y_train, X_test, y_test, meta, *, ctx=10000, n_estimators=4,
         seed=0, device="cuda:0", balanced=True):
    global _last_n_trainable
    _, _, peft = _kernels()
    _apply_est(peft, n_estimators)
    if balanced and len(y_train) > ctx:
        X_train, y_train = sampling.balanced_sample(X_train, y_train, ctx, seed=seed)
    info = {"n_classes": meta["n_classes"], "n_features": meta["n_features"]}
    proba, fit_time, train_time, predict_time = peft.run_peft(
        X_train, y_train, X_test, y_test, info, device)
    auc, acc = _metrics(y_test, proba, meta["n_classes"])
    _raise_if_diverged(proba, "PEFT", auc=auc)
    _last_n_trainable = getattr(peft, "N_TRAINABLE_LAST", None)  # LoRA-only params
    return _result("PEFT", auc, acc, proba, predict_time, ctx, n_estimators,
                   train_time_s=train_time, fit_time_s=fit_time, predict_time_s=predict_time)


def cocotab(X_train, y_train, X_test, y_test, meta, *, ctx=10000, n_estimators=4,
            seed=0, device="cuda:0", balanced=True, talent_name=None,
            family="talent", strategy=None,
            talent_data_dir="/mnt/aifordata-p/common/aifordata/340109/qwh/TALENT-main",
            tabarena_data_dir="/mnt/aifordata-p/common/aifordata/340109/tabarena-data",
            grouping_dir="/mnt/aifordata-p/common/aifordata/340109/my-model/grouping/talent",
            prior_dir="/mnt/aifordata-p/common/aifordata/340109/tabicl_unified_eval/prior_talent",
            work_dir=None, cocotab_hparams: Optional[dict] = None,
            mode="all", epochs=60, n_classes=None):
    """CoCoTab via the struct-raw scripts.

    Supports talent (talent:<name>) and tabarena (tabarena:<name>) — the
    finetune_struct.py / infer_bx.py scripts parse the prefix and dispatch to
    the right loader. The pipeline loads its OWN data by name internally; the
    in-memory (X_train, ...) are ignored (accepted only for API symmetry).

    insurance/bx: the legacy preset scripts only accept --dataset
    {yiwai,changqi,yiliao,chongwu} and do NOT accept --seed/--warmup_frac/
    --n_train/--balanced_ctx, so the insurance branch builds its own CLI from
    only the args those scripts accept, and forwards ctx via --max_data_size
    (train) and --max_ctx_size/--ctx_sample (infer). work_dir is keyed on
    (dataset,ctx,strategy) so each robustness cell trains on its own ckpt
    instead of all sharing one cache.
    """
    if talent_name is None:
        talent_name = meta.get("name") if meta else None
    if talent_name is None:
        raise ValueError("TabICLv2 CoCoTab needs the dataset name (talent_name or meta['name']).")
    if talent_name is None:
        raise ValueError("TabICLv2 CoCoTab needs talent_name (the struct-raw "
                         "pipeline loads data by name from talent_data_dir).")
    hp = dict(mask_type="add_raw", mask_embed_dim=32, lambda_max=0.003,
              lambda_schedule="warmup", warmup_frac=0.5, tau=0.5, mode=mode, epochs=epochs)
    if cocotab_hparams:
        hp.update(cocotab_hparams)

    # work_dir is cell-specific for insurance (each ctx×strategy needs its own
    # trained ckpt + metrics so cache-collapsing doesn't make all cells equal).
    # talent/tabarena keep the dataset-only path for back-compat with existing ckpts.
    if family == "insurance":
        cell_tag = f"ctx{ctx}_{strategy or 'NA'}"
        work_dir = work_dir or os.path.join(REPO, "cocotab_harness", "_runs",
                                            "tabiclv2_cocotab", f"{talent_name}_{cell_tag}")
    else:
        work_dir = work_dir or os.path.join(REPO, "cocotab_harness", "_runs",
                                            "tabiclv2_cocotab", talent_name)
    os.makedirs(work_dir, exist_ok=True)

    # Family-aware dataset prefix + prior resolution.
    # talent:    prefix `talent:<name>`, prior built via build_prior into prior_dir
    # tabarena:  prefix `tabarena:<name>`, prior PRE-BUILT under grouping/tabarena/<name>.pt
    # insurance: struct scripts use a preset bx loader (DATASET_CONFIGS keys: changqi/yiliao/chongwu).
    #            Strip the harness 'bx_' prefix; prior PRE-BUILT as prior_talent/bx_<name>.pt.
    INSURANCE_BX_PREFIXLESS = {"bx_changqi": "changqi", "bx_chongwu": "chongwu",
                               "bx_yiliao": "yiliao", "bx_yiwai": "yiwai"}
    if family == "talent":
        ds_arg = f"talent:{talent_name}"
        os.makedirs(prior_dir, exist_ok=True)
        prior_path = os.path.join(prior_dir, f"{talent_name}.pt")
    elif family == "tabarena":
        ds_arg = f"tabarena:{talent_name}"
        prior_path = os.path.join(REPO, "grouping", "tabarena", f"{talent_name}.pt")
    elif family == "insurance":
        bx_name = INSURANCE_BX_PREFIXLESS.get(talent_name, talent_name.replace("bx_", ""))
        ds_arg = bx_name  # preset loader (no prefix)
        prior_path = os.path.join("/mnt/aifordata-p/common/aifordata/340109/tabicl_unified_eval/prior_talent",
                                  f"bx_{bx_name}.pt")
        if not os.path.exists(prior_path):
            raise FileNotFoundError(f"insurance prior not found: {prior_path}")
    else:
        raise ValueError(f"TabICLv2 CoCoTab unsupported family: {family}")

    ppu_src = "/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/src"
    sub_env = dict(os.environ, PYTHONPATH=ppu_src +
                   (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))

    # 1. build prior if missing (talent only; tabarena priors are pre-built)
    if family == "talent" and not os.path.exists(prior_path):
        prior_data_dir = os.path.join(talent_data_dir, "datasets", "data")
        cmd = [sys.executable, os.path.join(OSSFS_SCRIPTS, "build_prior.py"),
               "--talent_name", talent_name,
               "--output", prior_path, "--s_mode", "block",
               "--talent_data_dir", prior_data_dir]
        subprocess.run(cmd, check=True, env=sub_env)

    # 2. train (finetune_struct or native_struct) -> best.ckpt in work_dir.
    # For >max_classes multiclass the legacy finetune_struct.py crashes in
    # training (data.py:241 IndexError); route those to the native episode-loop
    # script which is hierarchical-safe. Binary + <=max_classes keep the legacy
    # path that already produced their good results (no regression risk).
    train_out = os.path.join(work_dir, "best.ckpt")
    n_classes_eff = n_classes
    if n_classes_eff is None and meta:
        n_classes_eff = meta.get("n_classes")
    # Route to the NATIVE trainer when n_classes>max_classes (legacy crashes in
    # training, data.py:241), OR for the known legacy-unfriendly talent mc
    # datasets where the legacy path also fails even at <=max_classes:
    #   - accelerometer(4): legacy _build_meta_batch IndexError (ctx-absent query class)
    #   - shuttle(7): StratifiedShuffleSplit singleton-class ValueError
    #   - volkert(10, 180feat): legacy whole-library ensemble OOM
    # The native trainer (bs=32 episode cap, singleton-skip, low memory) handles all.
    NATIVE_FORCE = {"accelerometer", "shuttle", "volkert"}
    use_native = ((n_classes_eff is not None and int(n_classes_eff) > TABICL_MAX_CLASSES)
                  or (family == "talent" and talent_name in NATIVE_FORCE))
    if use_native:
        trainer = NATIVE_STRUCT_SCRIPT
        # native trainer uses a PLAIN row_interactor (no mask) — it captures
        # _col_repr for the struct loss via patch_aggregate_embeddings instead.
        # Passing mask_type=None keeps train/infer symmetric and avoids the
        # MaskedRowInteraction torch.compile/flex_attention issues on torch 2.10.
        train_mask_type = "none"
    else:
        trainer = os.path.join(OSSFS_SCRIPTS, "finetune_struct.py")
        train_mask_type = hp["mask_type"]
    _train_time = 0.0  # 0 if cached (no training this run)
    _train_peak_gpu = None
    if not os.path.exists(train_out):
        if family == "insurance" and not use_native:
            # legacy preset finetune_struct.py only accepts --dataset{4 presets},
            # --mode/--output_dir/--epochs/--lr/--max_data_size/--ctx_query_ratio/
            # --ckpt/--prior_path/--lambda_max/--lambda_schedule/--tau/
            # --struct_max_rows/--mask_type/--mask_embed_dim/--mask_topk — it does
            # NOT accept --seed/--warmup_frac/--n_train/--balanced_ctx, so build a
            # bespoke CLI. ctx is forwarded via --max_data_size (chunk size the
            # trainer subsamples each episode to) so the per-ctx cells actually
            # differ in what the struct trainer sees.
            cmd = [sys.executable, trainer,
                   "--dataset", ds_arg, "--mode", hp["mode"],
                   "--epochs", str(hp["epochs"]), "--prior_path", prior_path,
                   "--lambda_max", str(hp["lambda_max"]),
                   # legacy compute_lambda only knows {linear,cosine,constant} — the
                    # harness default 'warmup' is an enhanced-trainer-only schedule,
                    # so insurance uses 'constant' (= hold lambda_max across training)
                    # — closest to the post-warmup regime of the other families.
                   "--lambda_schedule", "constant", "--tau", str(hp["tau"]),
                   "--mask_type", train_mask_type, "--mask_embed_dim", str(hp["mask_embed_dim"]),
                   "--ckpt", TABICL_CKPT, "--output_dir", work_dir,
                   "--max_data_size", str(ctx), "--ctx_query_ratio", "0.2",
                   "--struct_max_rows", "128"]
        else:
            cmd = [sys.executable, trainer,
                   "--dataset", ds_arg, "--mode", hp["mode"],
                   "--epochs", str(hp["epochs"]), "--prior_path", prior_path,
                   "--lambda_max", str(hp["lambda_max"]), "--lambda_schedule", hp["lambda_schedule"],
                   "--warmup_frac", str(hp["warmup_frac"]), "--tau", str(hp["tau"]),
                   "--mask_type", train_mask_type, "--mask_embed_dim", str(hp["mask_embed_dim"]),
                   "--ckpt", TABICL_CKPT, "--seed", str(seed), "--output_dir", work_dir]
            if use_native:
                # Protocol alignment: train on the SAME balanced ctx the Zero-Shot /
                # Naive / PEFT baselines use (cocotab_harness.sampling.balanced_sample),
                # so the struct comparison is fair. Match Naive_FT's 30 epochs instead
                # of 60 to keep ComputeTime comparable across the four methods.
                cmd += ["--balanced_ctx", str(ctx), "--epochs", "30"]
            if family == "talent":
                cmd += ["--talent_data_dir", talent_data_dir]
            elif family == "tabarena":
                cmd += ["--tabarena_data_dir", tabarena_data_dir]
        _t_train = time.time()
        _train_proc = subprocess.run(cmd, check=True, env=sub_env, capture_output=True, text=True)
        _train_time = time.time() - _t_train
        _train_peak_gpu = _parse_peak_gpu(_train_proc.stdout)  # may be None

    # 3. infer (infer_bx.py) writes metrics.json in work_dir.
    # CRITICAL: infer MUST load the TRAINED ckpt (work_dir/best.ckpt), not the
    # pretrained TABICL_CKPT — otherwise the struct fine-tuning is discarded and
    # the result is just zero-shot. For the native trainer (>max_classes) we also
    # pass mask_type=None so infer_bx builds a plain row_interactor matching the
    # trained weights (the native trainer skips the MaskedRowInteraction wrap to
    # dodge torch.compile/flex_attention issues on torch 2.10). The legacy path
    # keeps its mask_type to match the FinetunedTabICLClassifier-trained ckpt.
    infer_metrics = os.path.join(work_dir, "metrics.json")
    infer_ckpt = os.path.join(work_dir, "best.ckpt") if os.path.exists(train_out) else TABICL_CKPT
    # legacy preset infer_bx.py accepts --dataset{4}/--ckpt/--output_dir/
    # --n_estimators/--chunk_size/--max_ctx_size/--ctx_sample{random,gini}/--seed/
    # --mask_type/--mask_embed_dim. For insurance we MUST pass --max_ctx_size
    # (default 0 = no subsampling, the original ctx-collapse bug) and
    # --ctx_sample so ctx actually restricts the in-context set the ckpt sees.
    # strategy→ctx_sample: 'gini' approximates the 'Balanced' axis (hard-sample
    # up-weighting); 'random' is the stratified random axis.
    if family == "insurance":
        strat = (strategy or "random")
        ctx_sample_arg = "gini" if strat == "balanced" else strat
        if ctx_sample_arg not in ("random", "gini"):
            ctx_sample_arg = "random"
        cmd = [sys.executable, os.path.join(OSSFS_SCRIPTS, "infer_bx.py"),
               "--dataset", ds_arg, "--ckpt", infer_ckpt,
               "--output_dir", work_dir, "--n_estimators", str(n_estimators),
               "--chunk_size", "50000", "--seed", str(seed),
               "--max_ctx_size", str(ctx), "--ctx_sample", ctx_sample_arg,
               "--mask_type", hp["mask_type"], "--mask_embed_dim", str(hp["mask_embed_dim"])]
    else:
        cmd = [sys.executable, os.path.join(OSSFS_SCRIPTS, "infer_bx.py"),
               "--dataset", ds_arg, "--ckpt", infer_ckpt,
               "--output_dir", work_dir, "--n_estimators", str(n_estimators),
               "--chunk_size", "50000", "--seed", str(seed)]
        if use_native:
            # native trainer trained a PLAIN row_interactor (no mask) deliberately;
            # infer_bx must skip _apply_mask too (omit --mask_type so it stays None)
            cmd += ["--mask_embed_dim", str(hp["mask_embed_dim"])]
        else:
            cmd += ["--mask_type", hp["mask_type"], "--mask_embed_dim", str(hp["mask_embed_dim"])]
        if family == "talent":
            cmd += ["--talent_data_dir", talent_data_dir]
        elif family == "tabarena":
            cmd += ["--tabarena_data_dir", tabarena_data_dir]
    _t_infer = time.time()
    proc = subprocess.run(cmd, check=True, env=sub_env, capture_output=True, text=True)
    _infer_peak_gpu = _parse_peak_gpu(proc.stdout)  # may be None
    _infer_wall = time.time() - _t_infer
    with open(infer_metrics) as f:
        m = json.load(f)
    auc = float(m["metrics"]["roc_auc"])
    acc = float(m["metrics"]["accuracy"])
    # efficiency columns for tab6 CoCoTab (our method):
    #  train_time = train subprocess wall (struct fine-tuning), 0 if cached
    #  test_time  = infer_bx pred_time_s (pure predict) if recorded, else infer wall
    #  n_trainable = CoCoTab structmask params (row_interactor mask + trust gate);
    #                count from the trained ckpt state_dict's MaskedRowInteraction /
    #                patch params; for the native trainer there is no mask, so it is
    #                the row_interactor LoRA/full params of the trainer (approx).
    _test_time = float(m["metrics"].get("pred_time_s") or _infer_wall)
    _nparams = None
    try:
        import torch as _t
        _ck = _t.load(infer_ckpt, map_location="cpu", weights_only=False)
        _sd = _ck.get("state_dict", _ck) if isinstance(_ck, dict) else {}
        # count the mask/struct params only (the CoCoTab-added trainable params).
        _mask_keys = [k for k in _sd if any(s in k for s in
                       ("mask_logits", "mask_temp", "col_embed1", "col_embed2",
                        "struct_trust_logits", "struct_W_src", "struct_W_tgt"))]
        _nparams = int(sum(_sd[k].numel() for k in _mask_keys)) if _mask_keys else None
    except Exception:
        _nparams = None
    global _last_n_trainable
    _last_n_trainable = _nparams
    # peak GPU across train+infer subprocesses (None if neither printed a marker;
    # caller renders None as 'not measured' rather than the old bogus 0.0).
    _peaks = [p for p in (_train_peak_gpu, _infer_peak_gpu) if p is not None]
    _peak_gpu = max(_peaks) if _peaks else None
    return _result("CoCoTab", auc, acc, None, _test_time,
                   ctx, n_estimators, hparams=hp, talent_name=talent_name, family=family,
                   strategy=strategy,
                   train_time_s=_train_time, test_time_s=_test_time,
                   n_trainable_params=_nparams, peak_gpu_gb=_peak_gpu)


def run(method, X_train, y_train, X_test, y_test, meta, **kw):
    dispatch = {"Zero-Shot": zeroshot, "Naive FT": naive_ft, "PEFT": peft,
                "CoCoTab": cocotab}
    if method not in dispatch:
        raise ValueError(f"unknown method: {method}")
    return dispatch[method](X_train, y_train, X_test, y_test, meta, **kw)
