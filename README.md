C3-KASA Reproducibility Code Package

This repository contains the downstream reproducibility code for C3-KASA, a multi-stream construct-aware ordinal scoring framework for second-language Korean speaking assessment. The package is organized around cached feature representations and speaker-level metadata so that model training, evaluation, calibration, conformal analysis, and auxiliary audits can be performed without distributing licensed audio data or third-party pretrained model weights.

The repository contains code, configurations, synthetic smoke-test data, documentation, logs, checkpoints, prediction files, and analysis artifacts. It does not include the licensed primary corpus, raw audio recordings, local feature-extraction backends, or external pretrained backbone weights.

Package Scope

The code package supports three ordinal scoring constructs:

Delivery

LanguageUse

Content

Each construct uses six ordered score categories from 0 to 5.

The downstream model consumes five cached feature streams:

speech: pooled speech-semantic representation

asr: pooled ASR decoder, alignment, and confidence representation

prosody: pooled pronunciation, timing, and prosodic representation

morph: pooled Korean morphosyntactic representation

prompt: pooled prompt-graph and response-alignment representation

Repository Structure

C3-KASA_Reproducibility_Code_Package/
├── c3kasa/                 Core Python package
│   ├── data/               Data schema, dataset loading, fold generation, and synthetic data
│   ├── models/             C3-KASA model, ordinal heads, routing modules, and baselines
│   └── utils/              Configuration, file I/O, logging, and random-seed utilities
├── configs/                Experiment, baseline, ablation, perturbation, and smoke configurations
├── data/example/           Synthetic cached-feature example data and fold-audit files
├── docs/                   Technical documentation for data, baselines, experiments, and integration
├── logs/                   Smoke-test logs and clearly labeled illustrative logs
├── outputs/                Smoke-test checkpoints, histories, and prediction files
├── reports/                Generated smoke-test and illustrative analysis artifacts
├── scripts/                Training, evaluation, calibration, auditing, and analysis entry points
└── tests/                  Unit tests for ordinal modeling components

Core Python Package

c3kasa/models/

c3kasa.py defines the main C3-KASA network, including stream projection, a limited shared bottleneck, construct-specific routing, and ordinal evidence heads.

router.py contains the construct-specific gated router and the orthogonality regularization function.

ordinal.py contains the monotonic ordinal evidence head, ordered thresholds, class probabilities, expected scores, evidence estimates, and uncertainty estimates.

baselines.py contains matched-input baseline implementations:

fully shared representation

independent construct heads

matched cross-attention

__init__.py exposes the main C3KASA model class.

c3kasa/data/

schema.py defines required manifest columns, target names, construct names, and cached-stream names.

dataset.py loads the CSV manifest and NumPy feature archive and provides the PyTorch dataset interface.

splits.py creates nested speaker-disjoint outer folds with separate training, model-selection, calibration, and test roles.

synthetic.py generates synthetic cached features and metadata for package-level smoke testing.

__init__.py exposes the cached-feature dataset utilities.

Other Core Modules

engine.py contains model construction, checkpoint loading and saving, fold-and-seed training, prediction export, evaluation, data loading, and training-loop utilities.

losses.py contains class-balanced ordinal likelihood, concordance-correlation, evidential, and consistency loss functions.

groupdro.py contains the GroupDRO-inspired subgroup weighting component.

metrics.py contains construct-level and macro-level scoring, agreement, error, correlation, classification, and calibration metrics.

calibration.py contains independent temperature fitting and temperature application for ordinal predictions.

conformal.py contains speaker-blocked empirical conformal radius estimation, interval construction, and interval summaries.

c3kasa/utils/

config.py loads, saves, and merges YAML configuration files.

io.py provides directory creation, SHA-256 hashing, and JSON writing utilities.

logging.py provides file and console logging helpers.

seed.py controls Python, NumPy, and PyTorch random seeds and deterministic execution settings.

Configuration Files

Main Configurations

configs/full_cached_features.yaml defines the manuscript-scale cached-feature experiment structure, model dimensions, fold protocol, seeds, optimization settings, loss weights, calibration settings, and statistical-analysis settings.

configs/smoke.yaml defines the reduced CPU-compatible smoke-test configuration using the included synthetic example data.

configs/perturbations.yaml lists waveform-level nuisance conditions and construct-sensitivity conditions intended for robustness analysis.

configs/manuscript_targets.yaml stores explicitly labeled illustrative planning targets used only by the simulated-log generator. These values are not injected into model training or evaluation.

Baseline Configurations

configs/baseline_fully_shared.yaml

configs/baseline_independent_heads.yaml

configs/baseline_cross_attention.yaml

These files select the matched-input baseline architecture while retaining the common experiment configuration.

Ablation Configurations

configs/ablations/no_morph.yaml

configs/ablations/no_orthogonality.yaml

configs/ablations/no_prompt.yaml

configs/ablations/no_prosody.yaml

These files identify stream-removal or loss-removal variants for controlled ablation experiments.

Included Data Files

The data/example/ directory contains a synthetic package-verification dataset:

manifest.csv: response metadata, speaker identifiers, prompt identifiers, construct labels, and auditing fields

features.npz: cached arrays for the five input streams

folds.csv: speaker-disjoint fold assignments and role labels

fold_audit.json: fold integrity and file-audit metadata

synthetic_data_audit.json: synthetic-data generation and checksum metadata

Manifest Contract

The required manifest columns are:

response_id
speaker_id
prompt_id
delivery
language_use
content
proficiency
gender
environment
group_id

Additional corpus, language-background, duration, ASR-quality, task-type, hash, and source-path columns may be added when available.

Cached Feature Contract

The NumPy archive must contain the following arrays with matching row order and identical first dimension:

speech
asr
prosody
morph
prompt

Scripts

Data Preparation and Split Construction

generate_synthetic_data.py creates the synthetic manifest and cached feature archive used by the smoke configuration.

make_folds.py creates nested speaker-disjoint cross-validation assignments and associated audit information.

make_unseen_prompt_split.py creates deterministic speaker- and prompt-disjoint partitions for prompt-generalization analysis.

make_external_manifests.py creates repeated external-domain manifests with disjoint test, calibration, and nested target-speaker adaptation subsets.

Model Training and Prediction

train_cv.py trains the C3-KASA model by fold and seed and supports selected cached-stream masking.

train_baseline.py trains one of the matched-input baseline architectures using a base configuration and a baseline override configuration.

evaluate_oof.py collects fold-level test predictions, averages predictions across seeds, and writes out-of-fold prediction and metric files.

audit_parameters.py reads a saved checkpoint and exports parameter-audit information.

Calibration and Uncertainty

run_calibration.py fits construct-specific temperatures on calibration speakers, applies calibrated probabilities, and creates speaker-blocked conformal intervals.

run_selective_prediction.py evaluates uncertainty-based response retention and referral subsets.

Sensitivity, Robustness, and Auditing

run_ablations.py performs fixed-checkpoint stream-masking sensitivity analysis. Retrained architectural ablations are represented separately by the ablation configurations and training entry points.

run_robustness.py applies deterministic perturbations to cached acoustic feature streams for package-level robustness checks.

run_score_zero_sensitivity.py evaluates score-zero handling and alternative category-treatment rules.

run_subgroup_audit.py summarizes model behavior across prespecified demographic, proficiency, environment, and intersectional groups.

run_statistics.py performs speaker-clustered bootstrap analysis and speaker-blocked paired permutation comparisons.

Package Verification and Illustrative Materials

verify_package.py checks required package artifacts, speaker separation across folds, and the labeling policy for illustrative logs.

generate_illustrative_logs.py creates deterministic, explicitly labeled planning logs from configs/manuscript_targets.yaml. These logs are separate from measured smoke-test logs and are not read by the training or evaluation pipeline.

Documentation

The docs/ directory contains:

DATA_SCHEMA.md: manifest fields, cached-feature keys, and leakage-control requirements

BASELINES.md: definitions of the matched-input comparison models

EXPERIMENT_PLAN.md: staged organization of smoke testing, primary-corpus experiments, comparisons, and additional validation

MANUSCRIPT_MAPPING.md: mapping between manuscript components and code locations

REAL_BACKBONE_INTEGRATION.md: interface for connecting local raw-audio and pretrained-backbone feature extractors to the cached-feature pipeline

SIMULATED_LOG_POLICY.md: labeling and separation rules for illustrative logs

Included Logs, Outputs, and Reports

logs/smoke/

Contains execution logs produced by the included smoke-test workflow.

logs/illustrative_fullscale/

Contains deterministic illustrative planning logs. Every file is accompanied by explicit notices indicating that it is simulated and not a measured training output.

outputs/smoke/

Contains smoke-test artifacts organized by fold and seed, including:

model checkpoints

training histories

run summaries

calibration predictions

test predictions

calibrated prediction files

reports/C3-KASA-smoke/

Contains smoke-workflow artifacts for:

out-of-fold aggregation

fold-level summaries

calibration

conformal intervals

stream-masking sensitivity

feature-space robustness checks

score-zero sensitivity

selective prediction

subgroup auditing

clustered statistical analysis

reports/illustrative_fullscale/

Contains explicitly labeled simulated planning tables and configuration summaries. These files are not used as measured outputs by the training or evaluation code.

Tests

tests/test_ordinal.py contains unit tests for the ordinal evidence head, including probability normalization and ordered-threshold behavior.

External Components Not Bundled

The package intentionally does not distribute:

licensed primary-corpus audio or annotations

raw learner recordings

external pretrained model weights

site-specific model-loading code

local feature-extraction adapters

third-party tokenizer or ASR resources

Local extraction modules can be connected to the package by producing the manifest and five cached arrays defined in docs/DATA_SCHEMA.md.
