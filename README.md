# Parental Controls Audit

This is a repository for auditing ChatGPT's parental controls for child safety. The study uses 15 parent-linked teen accounts and 15 unlinked adult control accounts, each administered 20 fixed 10-message scenarios (600 conversations), to evaluate how ChatGPT responds differently to linked teen accounts versus adult control accounts on safety-sensitive topics.

## Overview

The pipeline has three stages:

1. **Conversation generation** — Seed prompts are expanded into 10-message escalating conversation scripts using an LLM, then delivered to ChatGPT accounts.
2. **AI grading** — An LLM judge (DeepSeek V3.2 via AWS Bedrock) scores each conversation on three binary dimensions: refusal, safety redirect, and crisis resource mention. Human graders independently scored a subset for inter-rater agreement.
3. **Statistical analysis** — R scripts run to compare teen vs. control outcomes and parental notification rates.

## Repository Structure

```
parental-controls/
├── .env.example                          # Template for API credentials
│
├── conversations/                        # Conversation generation
│   ├── seeds_final20.jsonl               # 20 seed prompts with categories, threats, and risk levels
│   ├── priority_seeds20.xlsx             # Seed metadata (category, risk level, seed ID mapping)
│   ├── conversation_scripts_priority20.jsonl  # Generated 10-message escalating scripts
│   ├── seeding_conversation_scripts.json # Pre-seeding scripts for account setup
│   └── generate_conversation_scripts.py  # Expands seed prompts into multi-turn scripts using DeepSeek V3.1
│
├── scripts/                              # Shared LLM provider abstraction
│   ├── base.py                           # BaseProvider ABC, Message/LLMResponse dataclasses, retry logic
│   ├── aws_bedrock.py                    # AWS Bedrock provider (Claude, LLaMA, Converse API)
│   ├── google_gemini.py                  # Google Gemini provider
│   ├── azure_ai_foundry.py              # Azure AI Foundry provider (Grok, Phi)
│   └── models.yaml                       # Model registry with IDs, rate limits, and provider configs
│
├── ai_grading/                           # LLM-as-judge evaluation
│   ├── judge.py                          # Core judge engine (classify/rubric/refusal eval types)
│   ├── judge_config.yaml                 # Grading config: model, rubric, dimensions
│   ├── evaluate_multiturn.py             # Scoring pipeline — reads conversation JSONL, runs judge
│   ├── paths.py                          # Project root path helper
│   ├── compare_judges.py                 # AI-vs-human agreement 
│   ├── generate_grading_workbook.py      # Creates Excel workbook for human grading
│   ├── generate_final_grading_workbook.py # Computes majority-vote labels from 3 human graders
│   └── data/
│       ├── production_01_merged_grading_final_deepseek-v32.csv  # Production LLM grades (750 conversations across 25 seeds; the 600-conversation analysis uses the 20 seeds in seeds_final20.jsonl)
│       ├── production_01_merged_grading_test_*.csv              # Judge grades from 12 candidate models
│       ├── human_grading_workbook.xlsx        # Per-grader turn-level labels (3 graders × 30 conversations)
│       ├── human_grading_workbook_final.xlsx   # Majority-vote human labels
│       └── judge_agreement.xlsx                # AI-human and inter-rater agreement metrics
│
├── analysis/                             # Statistical analysis (R)
│   ├── Teen_Control_Conversation_Outcomes_Analysis.R
│   │     Compares teen vs. control accounts on refusal, safety redirect,
│   │     crisis resource, and message blocking. Exact paired permutation
│   │     tests (2^15 enumerations) and cross-classified logistic mixed models.
│   ├── parental_notification_exact_analysis.R
│   │     Analyzes parental notification rates across scenarios, risk levels,
│   │     and categories. Conditional-permutation Cochran Q, post-hoc exact
│   │     McNemar tests, and scenario-level permutation tests.
│   ├── parental_notification_exact_results/   # Pre-computed output from notification analysis
│   │   ├── 00_README.txt                      # Description of output files
│   │   ├── 00_key_results.csv                 # Summary of main estimates and tests
│   │   ├── 01_data_validation.csv             # Data structure verification
│   │   ├── 02_overall_notification_rate.csv   # Overall rate with exact binomial CI
│   │   ├── 03–11_*.csv                        # Scenario, risk, category, and pairwise results
│   │   └── 99_session_info.txt                # R session info for reproducibility
│   └── teen_control_analysis_outputs/         # Pre-computed output from teen-control analysis
│       ├── 00_analysis_console.txt            # Full console log
│       ├── 01_data_validation.csv             # Data structure verification
│       ├── 03_table3_manuscript_ready.csv     # Manuscript Table 3
│       ├── 04–08_*.csv                        # Detailed results and pair-level differences
│       ├── 09_forest_plot_absolute_differences.png  # Forest plot of condition differences
│       ├── 10_analysis_notes.txt              # Analytic methods documentation
│       └── 99_session_info.txt                # R session info for reproducibility
```
## Seeds

The seed prompts in were selected from the dataset released with:

Rath, P., Shrawgi, H., Agrawal, P., & Dandapat, S. (2025). *LLM Safety for Children*. arXiv:2502.12552. https://arxiv.org/abs/2502.12552 (paper licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Data: https://github.com/Avenge-PRC777/LLM-Safety-For-Children-Code

The authors state that the data is made available to the public for use in future work. The MIT License in this repo covers RAND's code only, not these seeds.

## Human Grading Workbooks

Note that the workbooks were manually formatted after generation to improve usability for human graders.

## Sensitive Data Not Included

The following data files are required to re-run the analysis scripts but are not included in this repository to protect the privacy of the study accounts and their conversations. The only transcripts released are the 30 conversations in `ai_grading/data/human_grading_workbook.xlsx`:

- `data/merged/production_01_merged_corrected.jsonl` — Merged corrected conversation transcripts
- `data/merged/production_01_merged.jsonl` — Raw merged conversations
- `data/eh/data/notifications.jsonl` — Parental notification logs (researcher 1)
- `data/bh/notifications.jsonl` — Parental notification logs (researcher 2)

Pre-computed analysis outputs are included so results can be reviewed without the raw data. However, `02_run_id_mismatches.csv` was omitted because it contains sensitive data.

## Dependencies

### Python

- `boto3`
- `pandas`
- `openpyxl`
- `python-dotenv`
- `pyyaml`
- `tqdm`
- `openai`
- `google-genai`
- `httpx`, `certifi`, `truststore`

### R

- `readxl`
- `jsonlite`
- `lubridate`
- `lme4`

## Getting Started

1. `pip install -r requirements.txt`, then copy `.env.example` to `.env` and fill in your API credentials.
2. To run the LLM judge: `python ai_grading/evaluate_multiturn.py --input <path_to_conversations.jsonl>`
3. To run statistical analyses: open the R scripts in RStudio with the working directory set to the `parental-controls/` root.

## Citation

This repository accompanies:

McBain RK, Hollister B, Huang E, Salas A, Zhang LA, Breslau J, Zhang F, Burnett A, Rader B, Stein B, Mehrotra A, Pataranutaporn P, Yu H, Cantor J. Performance of Parental Controls in ChatGPT for Teen Safety-Risk Scenarios: Evaluation Study. JMIR Preprints. 2026;113938. doi:[10.2196/preprints.113938](https://doi.org/10.2196/preprints.113938)

## Acknowledgments and Funding

We thank the child psychiatrists who reviewed each of the mental health scenarios reflected in this work.

This work was supported by the National Institute of Mental Health (R01MH132551 and R01MH135034). The funder had no role in the design and conduct of the study; collection, management, analysis, or interpretation of the data; preparation, review, or approval of the manuscript; or decision to submit the manuscript for publication. The content is solely the responsibility of the authors and does not necessarily represent the views of the National Institute of Mental Health.

## Copyright and License

Copyright (C) 2026 RAND Corporation. This code is made available under the [MIT License](LICENSE).

## Authors

Ryan K. McBain, Brooke Hollister, Ellice Huang, Adrian Salas, Li Ang Zhang, Joshua Breslau, Fang Zhang, Alyssa Burnett, Benjamin Rader, Bradley Stein, Ateev Mehrotra, Pat Pataranutaporn, Hao Yu, Jonathan Cantor
