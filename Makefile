PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
export PYTHONPATH := src

.PHONY: env-check audit-licenses fetch-malinois fetch-tdc data-reg-sample data-cds-sample data-admet-sample check-splits \
	teacher-a-smoke teacher-x-smoke train-reg-ridge train-reg-smoke \
	train-bind-smoke train-precision-smoke test release-check

env-check:
	$(PYTHON) -m minimol.cli env-check

audit-licenses:
	$(PYTHON) -m minimol.cli audit-licenses

fetch-malinois:
	$(PYTHON) -m minimol.cli data fetch-malinois

fetch-tdc:
	$(PYTHON) -m minimol.cli data fetch-tdc

data-reg-sample:
	$(PYTHON) -m minimol.cli data reg-sample --out data/processed/reg_sample --n 40

data-cds-sample:
	$(PYTHON) -m minimol.cli data cds-sample --out data/processed/cds_sample

data-admet-sample:
	$(PYTHON) -m minimol.cli data admet-sample --out data/processed/admet_sample

data-bind-sample:
	$(PYTHON) -m minimol.cli data bind-sample --out data/processed/bind_sample

data-precision-sample:
	$(PYTHON) -m minimol.cli data precision-sample --out data/processed/precision_sample

check-splits: data-reg-sample
	$(PYTHON) -m minimol.cli check-splits --manifest data/processed/reg_sample/manifest.json

teacher-a-smoke:
	$(PYTHON) -m minimol.cli teacher carbon-a-smoke

teacher-x-smoke:
	$(PYTHON) -m minimol.cli teacher carbon-x-smoke --with-metric 0.2 --without-metric 0.4

train-reg-ridge: data-reg-sample
	$(PYTHON) -m minimol.cli train reg-ridge --data data/processed/reg_sample/data.parquet --out artifacts/reg_ridge

train-reg-smoke: data-reg-sample
	$(PYTHON) -m minimol.cli train reg --config configs/smoke/reg.yaml --out artifacts/reg_smoke

train-bind-smoke: data-bind-sample
	$(PYTHON) -m minimol.cli train bind --config configs/smoke/bind.yaml --out artifacts/bind_smoke

train-precision-smoke: data-precision-sample
	$(PYTHON) -m minimol.cli train precision --config configs/smoke/precision.yaml --out artifacts/precision_smoke

eval-bind-baselines: data-bind-sample
	$(PYTHON) -m minimol.cli eval bind-baselines --data data/processed/bind_sample/data.parquet --out artifacts/bind_baselines

eval-controls: data-reg-sample
	$(PYTHON) -m minimol.cli eval controls --data data/processed/reg_sample/data.parquet --out artifacts/reg_controls

eval-ood: data-admet-sample
	$(PYTHON) -m minimol.cli eval ood --data data/processed/admet_sample/data.parquet --out artifacts/admet_ood

eval-motif: data-reg-sample
	$(PYTHON) -m minimol.cli eval motif --data data/processed/reg_sample/data.parquet --out artifacts/motif_baseline --motif TATAAA --motif CCAAT --motif GGGCGG

eval-rank: 
	$(PYTHON) -m minimol.cli eval rank-benchmark --out artifacts/rank_benchmark --limit 8

train-reg-5m: data-reg-sample
	$(PYTHON) -m minimol.cli train reg --config configs/reg_5m.yaml --out artifacts/reg_5m

train-reg-10m: data-reg-sample
	$(PYTHON) -m minimol.cli train reg --config configs/reg_10m.yaml --out artifacts/reg_10m

train-reg-30m: data-reg-sample
	$(PYTHON) -m minimol.cli train reg --config configs/reg_30m.yaml --out artifacts/reg_30m

train-cds-5m: data-cds-sample
	$(PYTHON) -m minimol.cli train cds --config configs/cds_5m.yaml --out artifacts/cds_5m

test:
	$(PYTHON) -m pytest -q -m "not slow"

release-check:
	$(PYTHON) -m minimol.cli release-check

model-card:
	@echo "Pass metrics from a real run: python -m minimol.cli model-card --metrics artifacts/.../metrics.json --out artifacts/MODEL_CARD.md"

# Real local pilot; preparation refuses to overwrite an existing cache.
DECIDE_CACHE ?= artifacts/reg_decide_features_v1
DECIDE_SEED ?= 11
DECIDE_RUN ?= artifacts/reg_decide_seed$(DECIDE_SEED)
.PHONY: decide-prepare decide-train decide-summary decide-serve

decide-prepare:
	$(PYTHON) -m minimol.cli decide prepare --checkpoint artifacts/reg_5m_mask_v2_seed11/checkpoint_best.pt --data data/processed/malinois/data.parquet --out $(DECIDE_CACHE)

decide-train:
	$(PYTHON) -m minimol.cli decide train --config configs/decision/reg_pilot.yaml --cache $(DECIDE_CACHE) --out $(DECIDE_RUN) --seed $(DECIDE_SEED)

decide-summary:
	$(PYTHON) -m minimol.cli decide summary --runs artifacts/reg_decide_seed11 artifacts/reg_decide_seed23 artifacts/reg_decide_seed47 --cache $(DECIDE_CACHE) --out artifacts/reg_decide_summary.json

decide-serve:
	$(PYTHON) -m minimol.cli serve --decide-run $(DECIDE_RUN) --host 127.0.0.1 --port 8097

.PHONY: decision-lora-demo decision-lora-train
DECISION_BASE ?= Qwen/Qwen3-0.6B
DECISION_REVISION ?=
DECISION_DATA ?= artifacts/decision_demo/benchmark.jsonl
DECISION_OUT ?= artifacts/decision_lora_qwen06

decision-lora-demo:
	$(PYTHON) scripts/tune_decision_lora.py build-demo --out $(DECISION_DATA) --groups 400

decision-lora-train:
	$(PYTHON) scripts/tune_decision_lora.py train --model $(DECISION_BASE) --revision "$(DECISION_REVISION)" --data $(DECISION_DATA) --out $(DECISION_OUT)

.PHONY: git-hygiene git-hygiene-history
git-hygiene:
	$(PYTHON) scripts/check_repository_hygiene.py

git-hygiene-history:
	$(PYTHON) scripts/check_repository_hygiene.py --history
