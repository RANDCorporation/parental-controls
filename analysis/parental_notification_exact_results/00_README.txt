PARENTAL NOTIFICATION EXACT-TEST OUTPUT

Analysis date: 2026-10-09
Monte Carlo permutations: 100,000
Data constructed from raw sources (no pre-exported child_df.xlsx required)

DATA SOURCES
  Merged conversations: data/merged/production_01_merged_corrected.jsonl
  Notification files: data/eh/data/notifications.jsonl, data/bh/notifications.jsonl
  Seed metadata: parental-controls\conversations\priority_seeds20.xlsx
  LLM grades: parental-controls\ai_grading\data\production_01_merged_grading_final_deepseek-v32.csv

FILES
00_key_results.csv
  Compact manuscript-oriented summary of the main estimates and tests.
01_data_validation.csv
  Confirms the account-by-scenario structure and event count.
02_overall_notification_rate.csv
  Overall descriptive rate. The naive binomial CI does not account for clustering.
03_notification_by_scenario.csv
  Scenario counts, rates, and exact binomial CIs across the 15 accounts.
04_notification_by_risk_level.csv
  Descriptive conversation- and scenario-level summaries by risk level, including aggregate exact binomial CIs.
05_notification_by_category.csv
  Descriptive conversation- and scenario-level summaries by category, including aggregate exact binomial CIs.
06_global_scenario_tests.csv
  Conditional-permutation Cochran Q and maximum-concentration tests.
07_all_pairwise_exact_mcnemar.csv
  All 190 pairwise exact McNemar tests, with Holm adjustment across all pairs.
08_highest_scenario_exact_mcnemar.csv
  Easier-to-read subset comparing the highest-notification scenario with all others.
09_risk_level_tests.csv
  Scenario-level risk permutation test and ever-notified Fisher sensitivity test.
10_category_tests.csv
  Omnibus category permutation test plus focused self-harm sensitivity analyses.
11_manuscript_table_exact_binomial_ci.csv
  Manuscript-ready category, overall, and risk-level table using observed rates and Clopper-Pearson exact binomial 95% CIs.
99_session_info.txt
  R version, operating system, and attached package information.

INTERPRETATION NOTES
The pairwise McNemar comparisons are post hoc. Holm-adjusted P values control familywise error across every possible pair of scenarios.
Risk-level and category permutation tests treat the scenario as the resampling unit because risk and category do not vary within a scenario.
Exact binomial CIs in descriptive tables treat conversations as binomial observations and do not account for repeated accounts or scenarios. They must not be labeled as model-estimated or cluster-adjusted intervals.
The exact/permutation tests provide finite P values under sparse outcomes, but they do not create finite odds ratios when a comparison contains a zero cell.
