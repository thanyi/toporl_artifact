# TopoRL Artifact

This directory is a self-contained artifact snapshot for the TopoRL paper code release. It copies the runnable source tree, dataset construction scripts, evaluation metric scripts, state-representation code, and one selected pretrained victim-model weight without modifying the original project directory.

## What Is Included

`README / dataset construction`

- `docs/README.md`: original project-level usage notes.
- `rl_framework/README.md`: RL framework usage, dataset format, training, and evaluation examples.
- `rl_framework/utils/generate_dataset.py`: standard dataset JSON builder.
- `rl_framework/utils/generate_dataset_fast.py`: source-aware dataset builder.
- `rl_framework/utils/generate_dataset_from_src.py`: dataset builder with source mapping.

`Evaluation metrics`

- `rl_framework/asr_test.py`: main ASR@K, WASR, and recall-before/after evaluation script.
- `rl_framework/asr_min_score_eval.py`: threshold/min-score evaluation script.
- `rl_framework/asr_test_recall.py`: recall-oriented evaluation helper.
- `rl_framework/summarize_safe_top1_budget.py`: SAFE budget-summary helper.

`State representation`

- `rl_framework/env_wrapper.py`: MDP environment, mutation history, state construction, and transition logic.
- `rl_framework/utils/acfg/r2_acfg_features.py`: CFG/ACFG extraction, criticality scoring, and top-K block selection.
- `rl_framework/ppo_agent.py`: PPO policy/value network and action decoding.

`Bundled model weight`

- `detection_model/asm2vec-pytorch/model_best.pt`: the only bundled model weight, used by the default Asm2Vec local black-box setting.

The SAFE, jTrans, UniASM, GMN, and PPO source code is kept, but their weights/checkpoints are intentionally not bundled. To reproduce those settings, place the corresponding external weights back under the documented default paths or pass explicit paths on the command line.

## Not Included

Large raw datasets, IDA databases, generated workdirs, full logs, and non-Asm2Vec model weights are intentionally excluded. Place datasets under `rl_framework/datasets/...` or update the dataset JSON `binary_path` fields before running full experiments.

Excluded examples include full `BinaryCorp-3M`, full coreutils/binutils binaries, SAFE/jTrans/UniASM/GMN weights, PPO checkpoints, GMN IDBs/DBs, and mutation work directories.

## Environment

The artifact was prepared from a local environment using Ubuntu 20.04.6 LTS, Python 3.8.10, PyTorch 2.2.1, CUDA runtime 12.1, radare2 6.0.7, and an NVIDIA RTX 3080 GPU. The rewriting backend also depends on the original Uroboros-style toolchain and may require Python 2.7, `objdump`, `readelf`, `strip`, and a compatible GCC toolchain.

Install the Python 3 dependencies first:

```bash
cd toporl_artifact
python3 -m pip install -r requirements.txt
```

SAFE and GMN are TensorFlow-1-style components. If reproducing those victim models exactly, use the same legacy TensorFlow environment used by your experiment machine and provide their external checkpoints.

## Quick Checks

Check the artifact layout:

```bash
cd toporl_artifact
python3 tools/check_artifact_layout.py
```

Compile the main Python-3 RL files:

```bash
cd toporl_artifact
python3 -m py_compile \
  rl_framework/env_wrapper.py \
  rl_framework/ppo_agent.py \
  rl_framework/ppo_trainer.py \
  rl_framework/asr_test.py \
  rl_framework/utils/acfg/r2_acfg_features.py
```

## Example Commands

Build dataset metadata after placing binaries under `rl_framework/datasets/coreutils`:

```bash
cd toporl_artifact
python3 rl_framework/utils/generate_dataset.py
```

Train PPO against Asm2Vec:

```bash
cd toporl_artifact/rl_framework
python3 ppo_trainer.py \
  --dataset utils/dataset_train.json \
  --model-dir ../rl_models/asm2vec \
  --detection-method asm2vec
```

Evaluate ASR@K after training has produced a PPO checkpoint:

```bash
cd toporl_artifact
python3 rl_framework/asr_test.py \
  --dataset rl_framework/utils/dataset_test.json \
  --model-path rl_models/asm2vec/ppo_model_best.pt \
  --retrieval-model asm2vec \
  --env-detection asm2vec \
  --budget 20 \
  --save-path rl_framework/asr_workdir/asm2vec
```

For SAFE and jTrans, pass the corresponding model paths explicitly if you do not use the defaults:

```bash
--safe-checkpoint-dir detection_model/SAFE/experiments/output/last_run \
--safe-i2v-dir detection_model/SAFE/data/i2v
```

```bash
--jtrans-model-dir detection_model/jTrans/models/jTrans-finetune \
--jtrans-tokenizer-dir detection_model/jTrans/jtrans_tokenizer
```

These SAFE/jTrans paths are not populated with bundled weights in this reduced artifact. They are shown only to document where external weights should be placed.

## Notes For Paper Upload

Run commands from the artifact root unless a command explicitly says `cd toporl_artifact/rl_framework`. Most scripts assume repository-relative paths.

The included dataset JSON files may still reference `./rl_framework/datasets/...`. This is intentional: the raw binaries are not bundled, but the expected directory layout is preserved.

Generated outputs should go into ignored directories such as `rl_framework/asr_workdir/`, `rl_framework/train_workdir/`, or `rl_models/*/tensorboard/`.
