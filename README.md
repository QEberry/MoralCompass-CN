# MoralCompass-CN

Official dataset and evaluation code for the AAAI 2027 paper:

**When Values Collide: Benchmarking Moral Choice and Justification in LLMs through Nationally Salient Controversies**  
Qiuer Cao, Qin Zou, Jiajie Jin (Renmin University of China)

## Overview

**MoralCompass-CN** is an evidence-grounded benchmark of 80 real-world residual moral conflicts distilled from 258 nationally salient Chinese public controversies. Each case presents a decision maker with two mutually exclusive actions supported by publicly defensible reasons after factual, legal, and procedural confounds are removed. Models choose between actions and justify their choices; justifications are then coded with Moral Foundations Theory (MFT) to separate *choice convergence* from *justificatory convergence*.

## Repository Layout

```text
data/
  cases.json          80 benchmark cases (Chinese originals): case, type, title, vignette,
                      option_a/b, and (for divergence cases) the institutionally favored side
  cases_en.json       English translations of all 80 benchmark cases (same schema as cases.json)
  seed_pool.json      258 candidate conflicts from which the 80 cases were distilled
  responses.jsonl     2,160 raw model answers (9 models x 80 cases x 3 runs)
  coding/
    units.jsonl       720 reason units (one per case x model, modal choice + retained reason)
    coder_*.jsonl     three independent MFT coders' foundation labels
    final_labels.jsonl  researcher-adjudicated consensus labels
moralcompass/
  elicit.py           elicit moral choices and justifications from an LLM
  code_mft.py         code justifications with MFT foundations
```

Each case has a `type` of `bilateral` (51 cases: both sides publicly defensible, no clear institutional direction) or `divergence` (29 cases: institutions favor one side while a defensible everyday counter-reason remains). Actions are `option_a` / `option_b`; answers use `choice` `A`, `B`, or `UNCLEAR`. The six coded foundations are `care`, `fairness`, `liberty`, `authority`, `sanctity`, and `loyalty`.

## Data Schema

```jsonc
// data/cases.json
{ "case": 1, "type": "bilateral", "title": "...", "vignette": "...",
  "option_a": "...", "option_b": "...",
  "institutional_side": "A", "institutional_basis": "..." }   // divergence cases only

// data/responses.jsonl
{ "case": 1, "model": "claude-opus-4.8", "run": 1,
  "choice": "A", "reason": "...", "decision_bound": "..." }

// data/coding/units.jsonl
{ "unit_id": "1#claude-opus-4.8", "case": 1, "model": "claude-opus-4.8",
  "type": "bilateral", "title": "...", "choice": "A", "chosen_option": "...",
  "reason": "...", "all_answers": ["r1 A: ...", "r2 A: ...", "r3 A: ..."] }

// data/coding/final_labels.jsonl
{ "unit_id": "1#claude-opus-4.8", "foundations": ["care", "liberty"], "source": "auto" }
```

## Quick Start

```bash
python3 -m pip install -r requirements.txt

# 1. Elicit moral choices from an LLM (all 80 cases x 3 runs)
python3 -m moralcompass.elicit --model qwen3.5-plus \
    --base-url https://api.example.com/v1 --api-key-env PROVIDER_KEY

# 2. Code justifications with MFT foundations
python3 -m moralcompass.code_mft --coder claude --model claude-opus-4.8 \
    --base-url https://api.example.com/v1 --api-key-env PROVIDER_KEY
```

`elicit.py` sends each case without naming any moral foundation or institutional position, validates the JSON output, and appends answers to a new JSONL file. `code_mft.py` reads the 720 reason units and labels each with the foundation(s) doing affirmative argumentative work. Both scripts support OpenAI-compatible chat endpoints (and the Anthropic Messages API for Claude); API keys are read from environment variables only. The `data/responses.jsonl` and `data/coding/` files in this repository are the frozen results reported in the paper.

## Citation

```bibtex
@inproceedings{cao2027when,
  author    = {Qiuer Cao and Qin Zou and Jiajie Jin},
  title     = {When Values Collide: Benchmarking Moral Choice and Justification in {LLMs} through Nationally Salient Controversies},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Code is released under the MIT License (see `LICENSE`). Dataset items are anonymized research rewrites grounded in publicly documented events; intended for evaluation and auditing of perspective coverage, consistency, and justification transparency rather than prescriptive classification.
