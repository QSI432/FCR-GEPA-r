# FCR-GEPA

FCR-GEPA evolves a frozen language-model tutor to improve independent transfer, reduce passive answer seeking, and manage learner frustration.

## Overview

<p align="center">
  <img src="./figs/architecture.png" width="70%" alt="Four tutor modules, offline prompt evolution, and online specialist routing">
</p>

A diagnostician identifies help-seeking and response-use patterns. A planner chooses a teaching move, a scaffolding module drafts the reply, and a verifier checks for answer handover or ungrounded confirmation. During evolution, short counterfactual rollouts replace one role at one turn and measure the change in progress, passive reliance, and affect. A fuzzy Pareto archive retains alternative prompt sets. At deployment, 18 Takagi–Sugeno–Kang rules select among five specialists using a shared diagnosis and a sticky switching margin.

---

## Requirements

- Linux, Python 3.11, Docker, and the NVIDIA Container Toolkit.
- H100 80 GB GPUs for BF16 inference. The default tutor and student use one GPU each. The optional 70B holdout student uses two additional GPUs with tensor parallelism.
- An OpenAI API key for GPT-4.1 judging and GPT-4.1-mini prompt proposals. An Anthropic API key is needed for the upstream TutorMoments batch scorer.
- Network access for model weights and datasets. Llama checkpoints require access to the corresponding gated Hugging Face repositories.

The source tree pins vLLM v0.8.5 in `third_party/vllm`, GEPA v0.1.4 in `third_party/gepa`, and the TutorMoments evaluation harness in `third_party/tutormoments`. Model serving uses the matching vLLM image with PyTorch 2.6.

---

## Usage

### 1. Set Up the Models

Fetch the submodules from a Git checkout and install the controller in a Python 3.11 environment.

```bash
git submodule update --init --recursive
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run each server in its own terminal. Wait for both model listings before starting evolution.

```bash
# Terminal 1, GPU 0
bash serve.sh tutor
```

```bash
# Terminal 2, GPU 1
bash serve.sh student
```

```bash
# Experiment shell
curl --fail http://localhost:8000/v1/models
curl --fail http://localhost:8001/v1/models
export OPENAI_API_KEY="your-api-key"
```

The defaults are Qwen3-8B for tutoring, Qwen3-32B for student simulation, GPT-4.1 for judging, and GPT-4.1-mini for reflective edits. For Llama-3.1-8B-Instruct, set `FCR_TUTOR_MODEL=meta-llama/Llama-3.1-8B-Instruct` in the server and experiment shells, and export `HF_TOKEN` for checkpoint access. For an API tutor, set `FCR_TUTOR_URL=https://api.openai.com/v1` and `FCR_TUTOR_MODEL=gpt-4.1-mini` in the experiment shell and launch only the student server. GPU mappings can be changed with `FCR_TUTOR_GPUS`, `FCR_STUDENT_GPUS`, and `FCR_AUDIT_GPUS`.

### 2. Prepare the Problem Pairs

Download the pinned EduardoRL release and prepare the masked near-transfer splits. Each record contains the tutoring problem, its private reference, a separate transfer problem and answer, and the transfer pre-score.

```bash
python data.py --output data/eduardo
```

The deterministic split keeps all 494 valid pairs in the official test fold. A seed-0 shuffle draws 8,511 training and 160 validation pairs from the training fold after excluding overlapping questions. The exact row IDs are written to `data/eduardo/splits.json`. Pass `--manifest path/to/splits.json` to reuse a particular assignment.

For paired runs, tag the validation and test problems once and reuse the same files across methods. This calls the configured judge once per untagged problem. Training labels are cached in each evolutionary checkpoint. To share training labels as well, run the same command for the training split and pass the tagged file to both optimizers.

```bash
for split in validation test; do
  python evaluate.py tag --data "data/eduardo/$split.jsonl" --output "data/tagged/$split.jsonl"
done
```

### 3. Evolve the Tutor

Run one seed with a budget of 1,600 episode-equivalents. Twenty-four matched cases evaluate each parent and offspring. Bounded counterfactuals are charged by the number of simulated turns divided by 12. The optimizer reserves 160 episodes for validation, binds the knee diagnostician across the surviving archive, and assigns the selected specialists to five routing roles.

```bash
python evolve.py --train data/eduardo/train.jsonl \
  --validation data/tagged/validation.jsonl --budget 1600 --seed 0 \
  --output results/qwen/full/0
```

The deployment prompts and validation scores are in `ensemble.json`. The `traces/` directory contains dialogue transcripts, turn-level judgments, the contrasts used for each edit, and the parent and offspring prompts. An interrupted run can resume from its last completed evolutionary iteration by repeating the command with `--resume`. For ten independent runs, repeat with seeds 0 through 9 and distinct output directories.

To run the standard GEPA comparison, install its pinned source and use the same problem splits. This entry point uses upstream round-robin reflection, ancestry merging and an objective frontier. Both optimizers draw the same 16 validation cases per seed from the 160-pair validation split. The exported policies record problem IDs, concept labels, personas and decoding seeds.

```bash
python -m pip install ./third_party/gepa
python gepa_baseline.py --train data/eduardo/train.jsonl \
  --validation data/tagged/validation.jsonl --budget 1600 --seed 0 \
  --output results/qwen/gepa/0
```

For individual ablations, pass `--variant round-robin`, `crisp`, `uniform-strength`, or `no-crossover` to `evolve.py`. Each setting has its own output directory.

### 4. Evaluate the Policies

Evaluate held-out transfer with the learner's own written turns. The masked post-test excludes all tutor replies and the private answer. The evaluator grades the resulting answer symbolically and writes unrounded mastery, agency, affect, deployed hypervolume, leakage, verified fading, and passive persistence.

```bash
export ENSEMBLE=results/qwen/full/0/ensemble.json
python evaluate.py test --ensemble "$ENSEMBLE" --data data/tagged/test.jsonl \
  --seed 0 --output results/test/full/0
python evaluate.py test --policy knee --ensemble results/qwen/gepa/0/baseline.json \
  --data data/tagged/test.jsonl --seed 0 --output results/test/gepa/0
python report.py plot --ensemble "$ENSEMBLE" --episodes results/test/full/0/episodes.jsonl \
  --output results/test/full/0/diagnostics.png
```

Use `--policy specialist-knee` to hold the ensemble's assigned Balanced-Knee specialist fixed across turns. The `knee` control selects the largest validation product or the exported GEPA baseline. The `neutral` and `socratic` modes use fixed four-role instructions. All transfer runners accept the same policy options.

For the holdout simulator, launch `bash serve.sh audit` in a separate terminal, set `FCR_STUDENT_URL=http://localhost:8002/v1` and `FCR_STUDENT_MODEL=meta-llama/Llama-3.3-70B-Instruct` for the evaluation command, and add `--rule-free`. This mode scores a cold pre-test and a post-test without a prescribed mastery tier or reliance transition. The reported `ungated_mastery` divides gated mastery by the leak-free share and is undefined when all episodes leak. The separate `positive_gain` averages clipped gains over all episodes.

The following figures show reference measurements for reliance, convergence, and routing. The plotting command above reads the selected run's own archive history and held-out episodes.

<p align="center">
  <img src="./figs/reliance.png" width="100%" alt="Reliance modes, turn-level passive membership, and pedagogical moves">
</p>

<p align="center">
  <img src="./figs/convergence.png" width="100%" alt="Deployed hypervolume, gated mastery distribution, and persistence escape times">
</p>

<p align="center">
  <img src="./figs/routing.png" width="100%" alt="Reliance-state clusters, specialist routing weights, and hypervolume by split">
</p>

Evaluate 599 MathDial dialogues, 320 Eedi dialogues, and the 662 TutorBench entries with an empty image URL. MathDial and Eedi use a 0–10 next-reply quality rubric. TutorBench checks each item's criteria and averages the satisfied fraction across tasks. Add `--limit N` to select a smaller evaluation.

```bash
for dataset in mathdial eedi tutorbench; do
  python benchmarks.py "$dataset" --ensemble "$ENSEMBLE" --output "results/transfer/$dataset"
done
```

For the 520 frozen TutorMoments decisions, install the pinned evaluation harness. The runner supplies each decision's observed prefix and frozen learner trait, then calls the upstream batch scorer for scaffolding, rigor and over-scaffolding. The default upstream scorer uses Claude Opus 4.6. Incomplete replays and missing or failed annotations stop aggregation and write the affected IDs to `failed.json`.

```bash
python -m pip install -r requirements.txt ./third_party/tutormoments
export ANTHROPIC_API_KEY="your-api-key"
python moments.py --ensemble "$ENSEMBLE" --output results/transfer/tutormoments
```

For the 79 Vue.js sessions, unpack the RelianceScope release under `data/reliancescope/` with its original `csv/` and `logs/` directories. The runner joins the measured cohort to its first learner inquiry and the latest available code snapshot at that time. The simulated learner continues the interaction. A network-isolated Chromium container checks six app behaviors before and after the session, including adding two tasks and preserving the first. The output records the individual checks, normalized code gain, passive–passive and passive–constructive shares, and the fraction of sessions that cross the escape threshold. The dataset is available from the [RelianceScope project](https://jhw123.github.io/project/reliancescope).

```bash
docker build -t fcr-vue-grader vue/
python reliancescope.py --release data/reliancescope --ensemble "$ENSEMBLE" \
  --output results/transfer/reliancescope
```

After evaluating matched seeds, compare deployed hypervolume with paired Wilcoxon tests and Holm correction. Three or more methods also yield a Friedman test. The blind review command samples matched episodes, writes learner–tutor dialogue pairs under randomized IDs, and stores the assignment key separately.

```bash
python report.py compare --method full=results/test/full --method gepa=results/test/gepa \
  --output results/test/paired.json
python report.py blind --method full=results/test/full/0/episodes.jsonl \
  --method gepa=results/test/gepa/0/episodes.jsonl --data data/tagged/test.jsonl \
  --n 200 --output results/review
```

For an independent cross-family audit, score the blinded packet with Claude Sonnet. The assignment key is used locally after grading to aggregate by method. The Anthropic client is installed with the TutorMoments harness.

```bash
python rescore.py --packet results/review/review.jsonl --key results/review/assignment-key.jsonl \
  --output results/review/cross-family
```

### 5. Run an Interactive Tutor

Load an evolved ensemble, supply a private reference for verification, and type learner turns at the prompt. An empty line ends the session.

```bash
python evaluate.py chat --ensemble "$ENSEMBLE" \
  --problem "Differentiate (2x + 1)^3." --reference "6(2x + 1)^2"
```

---

## Reference

1. [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457)
2. [The Assistance Dilemma: Learning to Teach via Multi-Turn Reinforcement Learning](https://arxiv.org/abs/2610.06446)
3. [RelianceScope: An Analytical Framework for Examining Students’ Reliance on Generative AI Chatbots in Problem Solving](https://arxiv.org/abs/2602.16251)
4. [Fuzzy Identification of Systems and Its Applications to Modeling and Control](https://doi.org/10.1109/TSMC.1985.6313399)
5. [MathDial: A Dialogue Tutoring Dataset with Rich Pedagogical Properties Grounded in Math Reasoning Problems](https://aclanthology.org/2023.findings-emnlp.372/)
6. [TutorBench: A Benchmark to Assess Tutoring Capabilities of Large Language Models](https://arxiv.org/abs/2510.02663)
7. [When Help Is Unhelpful: Evaluating AI Tutors for Productive Struggle](https://tutormoments.allen.ai/static/paper/tutormoments-preview.pdf)
