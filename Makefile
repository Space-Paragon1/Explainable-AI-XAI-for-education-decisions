# XAI-ED — reproducible pipeline and developer commands.
#
#   make install     create .venv from uv.lock (all extras + dev tools)
#   make all         data → train → explain → evaluate → fairness → … → report (cached)
#   make check       lint + types + tests with coverage
#   make help        list every target
#
# Stages rerun only when their inputs change: the dataset, the code of that stage,
# or the settings (`.env` and the XAI_ED_* variables, captured in a stamp file).

SHELL := /bin/bash
.DEFAULT_GOAL := help

# Use the project's virtualenv when there is one; override with `make PYTHON=...`.
VENV   ?= .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
UV     ?= uv
export PYTHONPATH := src$(if $(PYTHONPATH),:$(PYTHONPATH),)

XAI := $(PYTHON) -m xai_ed.cli

# Artifact locations follow the settings (XAI_ED_DATA_DIR / XAI_ED_OUTPUTS_DIR).
DATA_DIR    ?= $(or $(XAI_ED_DATA_DIR),data)
OUTPUTS_DIR ?= $(or $(XAI_ED_OUTPUTS_DIR),outputs)
export XAI_ED_DATA_DIR    := $(abspath $(DATA_DIR))
export XAI_ED_OUTPUTS_DIR := $(abspath $(OUTPUTS_DIR))

PKG     := src/xai_ed
STAMPS  := $(OUTPUTS_DIR)/.stamps
DATASET := $(DATA_DIR)/student_data.csv
CONFIG  := $(STAMPS)/config.json
DATA_CONFIG := $(STAMPS)/data-config.json

# A step that is switched off writes no result. Without a trace of that, make would run it, and
# all that depends on it, again every time; so it leaves a marker, which stands in for the result.
NESTED_OFF := $(STAMPS)/nested-off
BENCHMARK_OFF := $(STAMPS)/benchmark-off
NESTED    := $(or $(wildcard $(NESTED_OFF)),$(OUTPUTS_DIR)/metrics/nested_cv.json)
BENCHMARK := $(or $(wildcard $(BENCHMARK_OFF)),$(OUTPUTS_DIR)/metrics/benchmarks.json)
# $(call mark-off,setting,marker): the marker is there exactly when the setting is off
mark-off = @if grep -q '"$(1)": false' $(CONFIG); then touch $(2); else rm -f $(2); fi

CORE_SRC := $(PKG)/config.py $(PKG)/settings.py $(PKG)/policy.py $(PKG)/data_loader.py $(PKG)/pipeline.py

# ── Pipeline ──────────────────────────────────────────────────────────────────

.PHONY: all data train explain evaluate nested quality checks confidence methods timeline missing fairness equity advice privacy benchmark report verify pipeline-clean

all: report explain ## Run every pipeline stage (cached)

data: $(STAMPS)/data ## Generate the synthetic dataset (kept if already up to date)
train: $(STAMPS)/train ## Split, train and calibrate the models
explain: $(STAMPS)/explain ## SHAP for every test student, LIME for a sample
evaluate: $(OUTPUTS_DIR)/metrics/metrics.json ## Test metrics with CIs, decision policies, CV, model tests
nested: $(NESTED) ## Is tuning worth it? Nested cross-validation with Optuna
quality: $(OUTPUTS_DIR)/metrics/explanation_quality.json ## Are the explanations and the advice right?
checks: $(OUTPUTS_DIR)/metrics/explanation_checks.json ## Do the explanations hold up, on real students too?
confidence: $(OUTPUTS_DIR)/metrics/explanation_confidence.json ## How sure is each student's explanation?
methods: $(OUTPUTS_DIR)/metrics/explanation_methods.json ## Rules, a small tree, effect curves and related features
timeline: $(OUTPUTS_DIR)/metrics/timeline.json ## How early can we predict? Models refitted at each week
missing: $(OUTPUTS_DIR)/metrics/missing.json ## What do missing records cost? Each model trained four ways
fairness: $(OUTPUTS_DIR)/metrics/fairness.json ## Group fairness per model
equity: $(OUTPUTS_DIR)/metrics/equity.json ## Who is missed, who is flagged without need, and what would help
advice: $(OUTPUTS_DIR)/metrics/advice.json ## Is the advice worth its effort, and who has to make it?
privacy: $(OUTPUTS_DIR)/metrics/privacy.json ## What models give away about their students, and what a guarantee costs
benchmark: $(BENCHMARK) ## The models on public datasets (after `xai-ed fetch`)
report: $(OUTPUTS_DIR)/report.md ## Markdown summary of the run

# The effective settings, rewritten only when they change, so that editing .env
# or an XAI_ED_* variable invalidates the stages that depend on it. Logging options, the
# number of worker processes and what only the running system uses are left out: they
# change no artifact.
$(CONFIG): FORCE | $(STAMPS)
	@$(XAI) config --log-level WARNING --exclude log_level,log_format,workers,api_keys_file,rate_limit_per_minute,narrative_writer,writer_url,writer_model,writer_key_file,writer_timeout,writer_options,advisor_capacity,live_model,study_dir,lti_file,demo > $@.tmp
	@if cmp -s $@.tmp $@; then rm $@.tmp; else mv $@.tmp $@; echo "settings changed -> $@"; fi

$(DATA_CONFIG): FORCE | $(STAMPS)
	@$(XAI) config --log-level WARNING --only data_dir,n_students,data_seed,scenario,prediction_week,missing_data > $@.tmp
	@if cmp -s $@.tmp $@; then rm $@.tmp; else mv $@.tmp $@; fi

$(STAMPS):
	@mkdir -p $@

# --sync leaves the committed dataset alone when it already matches the settings.
$(STAMPS)/data: $(PKG)/data_gen.py $(PKG)/simulator.py $(PKG)/weekly.py $(PKG)/missingness.py $(DATA_CONFIG)
	$(XAI) data --sync
	@touch $@

$(STAMPS)/train: $(STAMPS)/data $(CONFIG) $(CORE_SRC) $(PKG)/train_model.py $(PKG)/glassbox.py $(PKG)/manifest.py
	$(XAI) train
	@touch $@

$(STAMPS)/explain: $(STAMPS)/train $(PKG)/explain.py $(PKG)/glassbox.py $(PKG)/lime_explain.py
	$(XAI) explain
	@touch $@

$(OUTPUTS_DIR)/metrics/metrics.json: $(STAMPS)/train $(PKG)/evaluate.py $(PKG)/decision.py $(PKG)/inference.py $(PKG)/conformal.py
	$(XAI) evaluate

# Needs the split only, not the trained models: every model is fitted anew in the folds
$(NESTED): $(STAMPS)/train $(PKG)/tuning.py $(PKG)/evaluate.py $(PKG)/inference.py
	$(XAI) nested
	$(call mark-off,run_nested,$(NESTED_OFF))

# Scores the hand-set models and the hyperparameters the nested stage's search chose
$(OUTPUTS_DIR)/metrics/explanation_quality.json: $(STAMPS)/explain $(NESTED) $(PKG)/quality.py \
		$(PKG)/groundtruth.py $(PKG)/agreement.py $(PKG)/counterfactual.py $(PKG)/simulator.py $(PKG)/inference.py
	$(XAI) quality

# Fits every model anew, on the main dataset, on what is in data/external and on simulated courses
$(OUTPUTS_DIR)/metrics/explanation_checks.json: $(STAMPS)/train $(NESTED) $(PKG)/explanation_checks.py \
		$(PKG)/faithfulness.py $(PKG)/agreement.py $(PKG)/groundtruth.py $(PKG)/explain.py $(PKG)/benchmark.py \
		$(PKG)/inference.py $(wildcard $(PKG)/datasets/*.py) $(wildcard $(DATA_DIR)/external/*/*)
	$(XAI) checks

$(OUTPUTS_DIR)/metrics/explanation_confidence.json: $(STAMPS)/train $(PKG)/confidence.py $(PKG)/explanation_checks.py \
		$(PKG)/groundtruth.py $(PKG)/agreement.py $(PKG)/explain.py $(PKG)/simulator.py $(PKG)/inference.py
	$(XAI) confidence

$(OUTPUTS_DIR)/metrics/explanation_methods.json: $(STAMPS)/train $(PKG)/methods.py $(PKG)/rules.py $(PKG)/effects.py \
		$(PKG)/coalitions.py $(PKG)/groundtruth.py $(PKG)/agreement.py $(PKG)/explain.py $(PKG)/simulator.py
	$(XAI) methods

$(OUTPUTS_DIR)/metrics/timeline.json: $(STAMPS)/train $(PKG)/timeline.py $(PKG)/weekly.py $(PKG)/inference.py
	$(XAI) timeline

$(OUTPUTS_DIR)/metrics/missing.json: $(STAMPS)/train $(PKG)/missing_data.py $(PKG)/missing_equity.py \
		$(PKG)/missingness.py $(PKG)/equity.py $(PKG)/inference.py
	$(XAI) missing

$(OUTPUTS_DIR)/metrics/fairness.json: $(STAMPS)/train $(PKG)/fairness.py
	$(XAI) fairness

$(OUTPUTS_DIR)/metrics/equity.json: $(STAMPS)/train $(PKG)/equity.py $(PKG)/equity_audit.py $(PKG)/explain.py \
		$(PKG)/groundtruth.py $(PKG)/simulator.py $(PKG)/inference.py
	$(XAI) equity

$(OUTPUTS_DIR)/metrics/advice.json: $(STAMPS)/train $(PKG)/recourse.py $(PKG)/recourse_audit.py $(PKG)/counterfactual.py \
		$(PKG)/equity.py $(PKG)/explanation_checks.py $(PKG)/groundtruth.py $(PKG)/simulator.py $(PKG)/inference.py
	$(XAI) advice

$(OUTPUTS_DIR)/metrics/privacy.json: $(STAMPS)/train $(PKG)/privacy.py $(PKG)/inference.py
	$(XAI) privacy

# Reads data/external only; nothing here downloads anything
$(BENCHMARK): $(CONFIG) $(CORE_SRC) $(PKG)/benchmark.py $(wildcard $(PKG)/datasets/*.py) \
		$(PKG)/train_model.py $(PKG)/glassbox.py $(PKG)/evaluate.py $(PKG)/fairness.py $(PKG)/inference.py \
		$(wildcard $(DATA_DIR)/external/*/*)
	$(XAI) benchmark
	$(call mark-off,run_benchmarks,$(BENCHMARK_OFF))

$(OUTPUTS_DIR)/report.md: $(BENCHMARK) $(OUTPUTS_DIR)/metrics/explanation_quality.json $(OUTPUTS_DIR)/metrics/explanation_checks.json $(OUTPUTS_DIR)/metrics/explanation_confidence.json $(OUTPUTS_DIR)/metrics/explanation_methods.json $(OUTPUTS_DIR)/metrics/metrics.json $(NESTED) $(OUTPUTS_DIR)/metrics/timeline.json $(OUTPUTS_DIR)/metrics/missing.json $(OUTPUTS_DIR)/metrics/fairness.json $(OUTPUTS_DIR)/metrics/equity.json $(OUTPUTS_DIR)/metrics/advice.json $(OUTPUTS_DIR)/metrics/privacy.json $(PKG)/responsible_report.py
	$(XAI) report > /dev/null

verify: ## Check the artifacts of the current run (tests/test_artifacts.py)
	$(PYTHON) -m pytest tests/test_artifacts.py --artifacts $(OUTPUTS_DIR) -p no:cacheprovider

pipeline-clean: ## Delete generated models, metrics and explanations
	$(if $(strip $(OUTPUTS_DIR)),,$(error OUTPUTS_DIR is empty; refusing to delete from /))
	rm -rf $(OUTPUTS_DIR)/models $(OUTPUTS_DIR)/metrics $(OUTPUTS_DIR)/explanations \
	       $(OUTPUTS_DIR)/splits.json $(OUTPUTS_DIR)/report.md $(STAMPS)

.PHONY: FORCE
FORCE:

# ── Environment ───────────────────────────────────────────────────────────────

.PHONY: install lock

install: ## Create .venv from uv.lock with every extra and the dev tools
	$(UV) sync --all-extras --group dev
	$(UV) run pre-commit install

lock: ## Re-resolve uv.lock after changing dependencies in pyproject.toml
	$(UV) lock

# ── Quality ───────────────────────────────────────────────────────────────────

.PHONY: lint format typecheck test cov notebooks notebooks-render check paper docs reference package

lint: ## Ruff lint and format check
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format: ## Apply ruff fixes and formatting
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

typecheck: ## mypy (strict on the core modules)
	$(PYTHON) -m mypy

test: ## Run the test suite
	$(PYTHON) -m pytest

cov: ## Tests with coverage (fails under 85%)
	$(PYTHON) -m pytest --cov --cov-report=term-missing --cov-report=xml --cov-fail-under=85

NB_RUN ?= $(abspath .nb-run)

notebooks: ## Execute every notebook against a small fresh run (what CI does)
	env XAI_ED_N_STUDENTS=600 XAI_ED_LIME_N=20 XAI_ED_RUN_CV=false XAI_ED_CV_REPEATS=1 \
	    XAI_ED_NESTED_FOLDS=2 XAI_ED_NESTED_REPEATS=1 XAI_ED_INNER_FOLDS=2 XAI_ED_TUNING_TRIALS=3 \
	    XAI_ED_QUALITY_COHORTS=2 XAI_ED_CHECKS_STUDENTS=40 XAI_ED_CHECKS_REMOVAL_STUDENTS=10 \
	    XAI_ED_CHECKS_REFITS=2 XAI_ED_CONFIDENCE_REFITS=4 XAI_ED_CONFIDENCE_COURSES=2 \
	    XAI_ED_METHODS_STUDENTS=40 XAI_ED_METHODS_RELATED=5 XAI_ED_EQUITY_COURSES=2 \
	    XAI_ED_EQUITY_FRESH=2000 XAI_ED_ADVICE_COURSES=2 XAI_ED_ADVICE_STUDENTS=100 XAI_ED_ADVICE_REFITS=3 \
	    $(MAKE) --no-print-directory all DATA_DIR=$(NB_RUN)/data OUTPUTS_DIR=$(NB_RUN)/outputs
	env XAI_ED_DATA_DIR=$(NB_RUN)/data XAI_ED_OUTPUTS_DIR=$(NB_RUN)/outputs \
	    $(PYTHON) -m pytest --nbmake --nbmake-timeout=900 notebooks -p no:cacheprovider

notebooks-render: all ## Execute the notebooks on the full run and save them to docs/notebooks/
	$(PYTHON) scripts/render_notebooks.py

paper: ## Put the results of the current run into docs/paper/paper.md
	$(PYTHON) scripts/paper.py --outputs $(OUTPUTS_DIR)

.PHONY: pilot-session pilot-summary language-sheet study-new study study-status study-results lti-platform
STUDY_DIR ?= $(OUTPUTS_DIR)/study

pilot-session: ## Set up a usability session: make pilot-session CODE=P1
	$(PYTHON) scripts/pilot_session.py new $(CODE)

pilot-summary: ## Add up the usability sessions so far, and apply the stop rule
	$(PYTHON) scripts/pilot_session.py summary

study-new: ## Draw the cases of the experiment (CONDITIONS=none,bars,ranges for three)
	$(PYTHON) -m xai_ed.cli study new --folder $(STUDY_DIR) $(if $(CONDITIONS),--conditions $(CONDITIONS))

study: ## Run the experiment on :8001/app/#/study, storing no addresses; all else needs a key
	XAI_ED_STUDY_DIR=$(STUDY_DIR) $(PYTHON) -m uvicorn app:app --port 8001 --no-access-log

study-status: ## How many people took part so far; no results
	$(PYTHON) -m xai_ed.cli study status --folder $(STUDY_DIR)

study-results: ## The analysis of the protocol, once the study is closed
	$(PYTHON) -m xai_ed.cli study results --folder $(STUDY_DIR)

lti-platform: ## A stand-in for Canvas or Moodle on :9000, to try the launch (writes lti.json)
	$(PYTHON) scripts/lti_platform.py $(OUTPUTS_DIR)/lti.json

language-sheet: ## Every student text for a native speaker to check (needs Node)
	$(PYTHON) scripts/language_sheet.py

docs: ## Build the documentation site in site/ (downloads MkDocs Material when first run)
	uvx --from 'mkdocs-material>=9,<10' mkdocs build --strict

reference: ## Write docs/reference/ again after a change to the API, the settings or the commands
	$(PYTHON) scripts/reference.py

package: ## Build the Python package in dist/ and try it in an empty environment
	rm -f dist/*.whl dist/*.tar.gz
	$(UV) build --out-dir dist
	$(PYTHON) scripts/try_package.py dist

check: lint typecheck cov ## Lint, types and tests with coverage (CI adds the web app, notebooks and Docker)

# ── Web app (needs Node 22 or newer) ──────────────────────────────────────────

.PHONY: web web-dev web-check

web: web/dist/index.html ## Build the web app, which `make api` then serves at /app/

web/node_modules/.package-lock.json: web/package-lock.json
	npm --prefix web ci
	@touch $@

web/dist/index.html: web/node_modules/.package-lock.json web/package.json web/index.html web/vite.config.ts $(shell find web/src web/public -type f 2>/dev/null)
	npm --prefix web run build

web-dev: web/node_modules/.package-lock.json ## Web app on :5173 that follows your edits (run `make api` too)
	npm --prefix web run dev

web-check: web/node_modules/.package-lock.json ## Types and tests of the web app
	npm --prefix web run types
	npm --prefix web test

# ── Apps ──────────────────────────────────────────────────────────────────────

.PHONY: api dashboard docker-up docker-down

api: ## Serve the REST API on :8000, and the web app at /app/ once `make web` has built it
	$(PYTHON) -m uvicorn app:app --reload --port 8000

dashboard: ## Serve the Streamlit dashboard on :8501
	$(PYTHON) -m streamlit run dashboard.py

DEMO_DIR  ?= outputs/demo
DEMO_PORT ?= 7860
DEMO_ENV = XAI_ED_DATA_DIR=$(abspath $(DEMO_DIR)/data) XAI_ED_OUTPUTS_DIR=$(abspath $(DEMO_DIR)/outputs)

.PHONY: demo demo-class demo-serve
demo-class: ## A small simulated class in outputs/demo, with a few invented decisions
	set -a && . demo/settings.env && set +a && \
		$(MAKE) all DATA_DIR=$(DEMO_DIR)/data OUTPUTS_DIR=$(DEMO_DIR)/outputs
	test -s $(DEMO_DIR)/outputs/oversight/log.jsonl || $(DEMO_ENV) $(PYTHON) demo/fill.py

demo: ## What the public demonstration shows, on :7860: you can look, and nothing is saved
	@$(PYTHON) demo/port.py $(DEMO_PORT); case $$? in \
		0) $(MAKE) --no-print-directory demo-serve ;; \
		3) ;; \
		*) exit 1 ;; \
	esac

demo-serve: web demo-class
	$(DEMO_ENV) XAI_ED_DEMO=true XAI_ED_ADVISOR_CAPACITY=8 $(PYTHON) -m uvicorn app:app --port $(DEMO_PORT)

docker-up: ## Build and start the API with the web app, and the dashboard
	GIT_COMMIT=$$(git rev-parse HEAD 2>/dev/null) docker compose up --build

docker-down: ## Stop the containers
	docker compose down

# ── Misc ──────────────────────────────────────────────────────────────────────

.PHONY: clean help

clean: ## Remove caches and build files (keeps data and outputs)
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml build dist web/dist *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -prune -not -path "./.venv/*" -exec rm -rf {} +

help: ## Show this help
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
