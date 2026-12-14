# Charts

## Tier 1 — Headline charts (4 figures, the core story)

┌─────┬───────────────────────────────────────────────────────────────────────────────────────────────┬───────────────────────────────────────────────────────────┐
│ # │ What it proves │ Path │
├─────┼───────────────────────────────────────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────┤
│ 1 │ REGLAR has the highest F1 averaged across both datasets, beating every published baseline │ Charts/15_paper_comparison/comparison_avg.png │
├─────┼───────────────────────────────────────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────┤
│ 2 │ REGLAR sits on the Pareto frontier of F1-vs-cost and F1-vs-LLM-calls; 12× cheaper than HopRAG │ Charts/17_complexity_cost/f1_vs_complexity_cost.png │
├─────┼───────────────────────────────────────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────┤
│ 3 │ Each REGLAR component contributes — the ladder from Vanilla RAG → REGLAR climbs monotonically │ Charts/02_reglar_progression/progression_grouped_bars.png │
├─────┼───────────────────────────────────────────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────┤
│ 4 │ REGLAR is robust across 4 runs × 3 LLMs — narrow box plots, low coefficient of variation │ Charts/14_reglar_robustness/robustness_boxplot_f1.png │
└─────┴───────────────────────────────────────────────────────────────────────────────────────────────┴───────────────────────────────────────────────────────────┘

## Tier 2 — Strong supporting (3 figures, main body if space)

┌─────┬────────────────────────────────────────────────────────────────────────────────────────────────────────┬──────────────────────────────────────────────────┐
│ # │ What it proves │ Path │
├─────┼────────────────────────────────────────────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────┤
│ 5 │ REGLAR uses 3 LLM calls vs HopRAG's ~40 — efficiency advantage made visceral │ Charts/16_llm_calls/llm_calls_log.png │
├─────┼────────────────────────────────────────────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────┤
│ 6 │ Ranked F1 + EM with calls and cost-per-1K-queries annotated per row — single chart with all three axes │ Charts/17_complexity_cost/f1_calls_cost_bars.png │
├─────┼────────────────────────────────────────────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────┤
│ 7 │ Master heatmap of every method × dataset on F1/EM/Recall@K │ Charts/01_leaderboard/leaderboard_heatmap.png │
└─────┴────────────────────────────────────────────────────────────────────────────────────────────────────────┴──────────────────────────────────────────────────┘

## Tier 3 — Appendix / supplementary (6 figures + numbers)

┌─────┬──────────────────────────────────────────────────────────────────────────┬──────────────────────────────────────────────────────────────────────────────────────────┐
│ # │ What it shows │ Path │
├─────┼──────────────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
│ 8 │ Coefficient of variation per approach across runs — robustness drilldown │ Charts/14_reglar_robustness/robustness_cv_heatmap.png │
├─────┼──────────────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
│ 9 │ Per-LLM × method F1 heatmap — generalisation across model choice │ Charts/10_llm_breakdown/f1_method_x_llm.png │
├─────┼──────────────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
│ 10 │ Pairwise win-rate matrix │ Charts/11_ranking/win_rate_matrix.png │
├─────┼──────────────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
│ 11 │ Hyperparameter sensitivity for each baseline family │ Charts/05_hyperparameter_sweeps/{hybrid_alpha,bm25_rerank_ntop,dense_embedder}\_sweep.png │
├─────┼──────────────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
│ 12 │ Multi-metric radar │ Charts/09_radar/radar_per_dataset.png │
├─────┼──────────────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────────────────┤
│ 13 │ Numeric summary table (LaTeX-ready CSV) │ Charts/13_summary_table/summary_table.png + summary_per_family_dataset.csv │
└─────┴──────────────────────────────────────────────────────────────────────────┴──────────────────────────────────────────────────────────────────────────────────────────┘

GPT-4.1-mini-only variants (for "best LLM" framing)

Same paths with \_gpt-4-1-mini suffix, e.g. Charts/02_reglar_progression_gpt-4-1-mini/progression_grouped_bars.png. Useful if your supervisor prefers a single-LLM headline rather than the averaged view.

What I'd send to the supervisor

If forced to pick one email with 4 attachments + a CSV:

Charts/15_paper_comparison/comparison_avg.png ← #1 headline
Charts/17_complexity_cost/f1_vs_complexity_cost.png ← Pareto story
Charts/02_reglar_progression/progression_grouped_bars.png ← ablation
Charts/14_reglar_robustness/robustness_boxplot_f1.png ← robustness
Charts/15_paper_comparison/all_published_results.csv ← audit table for any number on figure 1
