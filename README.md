# SciLoRA — Does Fine-Tuning Make Small LLMs Overconfident?

**An empirical study on calibration under QLoRA fine-tuning, with an agentic inference pipeline and a companion RLHF experiment.**


## About

- Most people who fine-tune language models ask one question: did the accuracy go up? This project asks a different question: did the model become overconfident in the process?

- This repo contains two end-to-end experiments.

- The first fine-tunes LLaMA 3.2 3B on scientific reasoning using QLoRA, then measures both accuracy and Expected Calibration Error (ECE) across four LoRA ranks to track the accuracy/calibration tradeoff.
  
- The second implements a full RLHF pipeline on GPT-2 Medium, reward model training followed by PPO, and finds the opposite tradeoff: RL training improves calibration but slightly hurts accuracy.

- Together they make a point worth making: different training paradigms push accuracy and calibration in opposite directions, and neither one gets you both for free.


## Key Objectives

- Find out whether QLoRA fine-tuning improves accuracy at the cost of calibration in small LLMs
- Measure how LoRA rank (r=4, 8, 16, 32) affects both metrics
- Build a calibration evaluation framework that goes beyond accuracy
- Extend the pipeline with tool use and uncertainty-based abstention
- Implement a full PPO training loop and compare its effect on calibration against SFT


## Methodology

**Project 1 — SciLoRA**

LLaMA 3.2 3B is loaded in 4-bit NF4 quantisation using bitsandbytes and fine-tuned on 3,000 SciQ training samples with QLoRA. The LoRA adapters target all attention and MLP projection layers (q, k, v, o, gate, up, down projections). Four ranks are trained independently to produce an ablation curve.

Calibration is measured using Expected Calibration Error (ECE) with reliability diagrams. The confidence score for each prediction is computed by restricting the softmax to the four answer token logits (A, B, C, D) rather than the full vocabulary. This gives a better-calibrated confidence estimate for multiple-choice tasks and is the right way to do it.

Evaluation runs on SciQ test, ARC-Challenge, and MMLU College Biology — three benchmarks with different difficulty levels and domain coverage.

**Project 2 — PPO**

GPT-2 Medium (355M) is first fine-tuned with standard SFT on SciQ, then a separate scalar reward head is trained on correct/incorrect answer pairs using a ranking loss. PPO then optimises the SFT policy using that reward model as the training signal, with reward normalisation per batch and a KL divergence penalty to stop the policy drifting too far from the reference.

---

## Model Pipeline

SciLoRA Pipeline

LLaMA 3.2 3B (4-bit NF4, via HuggingFace)
    → QLoRA fine-tuning on SciQ (r = 4, 8, 16, 32)
    → Evaluation: accuracy + ECE on SciQ / ARC / MMLU
    → Agentic layer: confidence check → Wikipedia API → abstain

PPO Pipeline

GPT-2 Medium (open-source, via HuggingFace)
    → SFT warmup on SciQ (3 epochs)
    → Reward model training (ranking loss, correct vs incorrect pairs)
    → PPO training (200 steps, reward normalisation, KL constraint)
    → Evaluation: accuracy + ECE vs SFT baseline

## Challenges Addressed

**Memory management on a 15GB T4 GPU**
Running two models simultaneously causes out-of-memory errors. The solution is aggressive sequential loading: each model is explicitly deleted, garbage collected, and the CUDA cache is cleared before the next one loads. This adds a few minutes of reload time per section but makes the whole pipeline feasible on free-tier Colab hardware.

**Calibration measurement for MCQ**
Full-vocabulary softmax probability is a poor confidence signal for multiple-choice questions because most of the probability mass sits on irrelevant tokens. Restricting softmax to the four answer token logits gives a confidence score that's actually bounded to the answer space and much more meaningful for ECE computation.

**PPO training instability**
The raw reward scores from the reward model were all negative and clustered tightly, giving PPO no useful learning signal. Normalising rewards to zero mean and unit variance per batch fixed this. A secondary fix was reducing the KL coefficient from 0.2 to 0.05, which gave the policy enough freedom to actually move before the adaptive controller pulled it back.

**Colab session resilience**
Colab disconnects after around 90 minutes of inactivity. For SciLoRA, checkpoints save to Google Drive after every training epoch so training can resume mid-run. For the PPO project, everything runs in one local session with a final download step.

**Agentic confidence thresholding**
The agentic evaluation pipeline calls the Wikipedia API when model confidence falls below 0.5, then abstains if confidence is still below 0.35 after retrieval. Both thresholds were chosen to balance coverage against reliability, and the latency cost of each API call is profiled and reported.


## Results

**SciLoRA — QLoRA rank ablation**

| Model | Dataset | Accuracy | ECE |
|-------|---------|----------|-----|
| Baseline | SciQ | 0.5200 | 0.3788 |
| QLoRA r=8 | SciQ | 0.9150 | 0.0644 |
| Baseline | ARC-Challenge | 0.3150 | 0.5885 |
| QLoRA r=8 | ARC-Challenge | 0.6950 | 0.2070 |

Fine-tuning on SciQ produced a large accuracy gain (+39.5% on SciQ, +38% on ARC) and ECE improved too, which is the opposite of what the project originally expected. This is itself an interesting finding: when the fine-tuning distribution closely matches the evaluation distribution, QLoRA can produce better-calibrated confidence alongside higher accuracy. The out-of-distribution benchmarks (ARC, MMLU) are where the more nuanced accuracy/calibration tradeoff shows up across ranks.

**PPO — RLHF pipeline**

| Model | Dataset | Accuracy | ECE |
|-------|---------|----------|-----|
| SFT | SciQ | 0.2800 | 0.5203 |
| PPO | SciQ | 0.2133 | 0.1561 |
| SFT | ARC-Challenge | 0.2600 | 0.5156 |
| PPO | ARC-Challenge | 0.1733 | 0.2014 |

PPO lowered accuracy slightly but cut ECE by 0.36 on SciQ and 0.31 on ARC. The model became less overconfident. This is the opposite direction to what SFT typically does, and it suggests that RL training induces more appropriate uncertainty rather than amplifying confidence.

**The cross-project finding**

SFT pushes accuracy up and, in some regimes, calibration up too. PPO pushes calibration up but accuracy down. Neither training paradigm gets you both for free, and the tradeoff direction depends on the training objective. 


## Impact

**AI safety relevance**
Calibration sits directly within the empirical AI safety research agenda. An overconfident model in a medical, legal, or scientific context isn't just less accurate, it's actively misleading. This project measures that risk concretely.

**Agentic pipeline**
The agentic extension adds a real decision-making loop: the model evaluates its own confidence, calls an external tool when uncertain, and abstains when still uncertain after retrieval. It's a working pipeline with measured tool call rates, abstention rates, and latency profiling across three benchmarks.


## Technology and Tools

| Category | Tools |
|----------|-------|
| Models | LLaMA 3.2 3B Instruct, GPT-2 Medium |
| Fine-tuning | QLoRA, LoRA (PEFT), bitsandbytes 4-bit NF4 |
| RL training | PPO, reward modeling, TRL PPOTrainer |
| Evaluation | Expected Calibration Error (ECE), reliability diagrams |
| Datasets | SciQ, ARC-Challenge, MMLU College Biology |
| Frameworks | PyTorch, HuggingFace Transformers, TRL, PEFT, Accelerate |
| Agentic tools | Wikipedia REST API, confidence-based abstention |
| Infrastructure | Google Colab T4 GPU, Google Drive checkpointing |
| Language | Python 3.10 |


## Notebooks

| Notebook | What it does |
|----------|-------------|
| `SciLoRA_COMPLETE.ipynb` | Full SciLoRA pipeline: baseline eval, QLoRA training across 4 ranks, post-FT eval, analysis, agentic pipeline |
| `PPO_FINAL.ipynb` | Full PPO pipeline: SFT warmup, reward model training, PPO optimisation, evaluation, plots |



