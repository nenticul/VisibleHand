# What the EC draft needs a reviewer to check

15 December 2026. Working results only. The conference [call](https://ec27.sigecom.org/call-for-contributions-acm/papers/) says reviewers can base the initial importance assessment on the summary. It also makes authors responsible for proof provenance. The two-page draft emphasizes the economic comparison and its assumptions. Reformat when the prescribed files are released.

## Closest comparisons

| Prior work | Consequence for this draft |
|---|---|
| [Zhang and Stadie, TMLR 2026](https://arxiv.org/abs/2608.02985) and [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1690/) | They study confounding around cutoffs, external controls and decision-relevant claims. Do not claim passive nonidentification or surprise concentration as new. Estimate the incremental penalty needed to make every dose unprofitable. |
| [Jacobs, June 2026](https://arxiv.org/abs/2606.11267) | Leakage can be observationally indistinguishable after recalibration. The opening example motivates an intervention and explicitly admits detectable alternatives. |
| [Xiao and Cheng, 2026](https://arxiv.org/abs/2609.02899) | Their stable rankings are compatible with our worst case. The evaluation now contrasts uniform cases, visible cases, known onsets and an oracle. |
| [Engelberg et al., December 2026](https://arxiv.org/abs/2612.05165), [Wu and Yang, December 2026](https://arxiv.org/abs/2612.13003) and [Arunkumar et al., November 2026](https://arxiv.org/abs/2611.21554) | Chronological models and anonymization have different information sets. Distinguish access, recall, score gain and whether an intervention exposes that gain. Anonymization can remove predictive information. |
| [Chen et al., September 2026](https://arxiv.org/abs/2609.20554) and [Turtel et al., September 2026](https://arxiv.org/abs/2608.28482) | Exposure can hurt and training rewards can change predictions. Our strategic gain is constrained to be profitable. Our Brier comparison holds reports fixed. |
| [Chen, Zhang and Hardt, ICML 2026](https://proceedings.mlr.press/v306/chen26gf.html) | Their leaderboard has multiple competing providers and endogenous training. We contract with one developer on the level of a score. The seven-cell stress calculation does not turn a linear payoff into a prize for winning. |
| [Saig et al., NeurIPS 2023](https://arxiv.org/abs/2306.11475), [NeurIPS 2024](https://arxiv.org/abs/2406.11118) and [December 2026](https://arxiv.org/abs/2612.06008) | Statistical contracts and the value of bundling already have strong antecedents. Here the buyer combines measurements of a single continuous deviation. The incentive cost depends on the distance traversed through a set of honest types. |
| [Bates et al.](https://arxiv.org/abs/2205.06812) and [Chugg, Ghosh and Ramdas, October 2026](https://arxiv.org/abs/2610.38872) | Strategic entry and optional stopping are distinct margins. We fix participation and audit length. Do not interpret the separate forward e-process as a solution to a strategic stopping game. |
| [Carroll](https://doi.org/10.1257/aer.20131159), [Juditsky and Nemirovski](https://arxiv.org/abs/1604.02576) and [Schlag, §3.3.5](https://homepage.univie.ac.at/karl.schlag/research/statistics/exacthypothesistesting8.pdf) | Credit robust contracts, affine detection and randomized reduction to endpoint observations. The proposed contribution is the deterrence objective, matching path and contrast, and finite menu comparison. |

The comparison is targeted, not an exhaustive priority search. Check later versions and related papers before claiming novelty. Several references are recent preprints. No citations were added for work whose findings the paper does not use.

## Release-ladder inference

[De Chaisemartin and D’Haultfœuille](https://doi.org/10.1257/aer.20181169) motivate inspecting negative weights under heterogeneous effects. [Borusyak, Jaravel and Spiess](https://doi.org/10.1093/restud/rdae007) motivate fitting untreated counterfactuals separately. Here exposure ends at a cutoff, so the clean comparison period follows the years of interest. Check that extrapolation rather than interpolation is defensible. The release-ladder counterexample conditions on the hypothetical dates. The Gaussian cutoff exercise uses actual annual support, paired random innovations across scenarios and a fixed trial count. The adjusted p-value is valid only under the stated error model and constant null.

## Independent proof review

1. Confirm that the buyer sees only joint audit measurements. The developer's utility is linear and the action held fixed throughout sampling. A separate certified payoff or verification channel can change the upper bound.
2. Verify the count test derivative at both boundary thresholds and the minimum average derivative argument. For an interval of honest offsets, verify the moving integral has no interior minimum below its endpoints. Only the known scalar case is an exact finite optimum.
3. Check convexity and rectangularity. The path argument needs all intermediate types and a common feasible response along the segment. Allocations constrained by cell capacities need a new analysis. All admissible laws include deterministic responses at attainable means.
4. Check the support of paired differences. Each coordinate shares the same original score. The correct support is bounded by the range including zero. The fine uses the signed contrast bound, which can exceed the raw score range.
5. The upper bound restricts nature to endpoint laws on a feasible line. A rule using only the best subset of interventions is still available to the larger menu. The reported intervals are mathematical bounds for the stated experiment, never sampling confidence intervals.
6. Verify that a census of a locked table is an exact-mean problem. The independent-draw bound does not apply to a verified census. The transfer exercise uses a finite hull fitted on the evaluated data. It supplies neither a population confidence region nor a lower bound on actual LLM exposure.

## What was observed

The [results](generated/results.json) contain the empirical scores, allocation thresholds, seven refits, control headroom, injections, LP solutions, transfer residuals and finite contracts. The transfer check holds out an algorithm family from hull fitting, not an independent time period. Honest means no added access to the target in this controlled exercise. The tree model's projected gap lies outside the logistic interval. That invalidates that coverage assumption. It does not by itself establish an excessive fine or misconduct.

A future experiment should lock interventions and test them on independently held-out model families, including mixed deviations. A channel invisible to every intervention is an immediate zero-weight counterexample. An empirical lower bound on a few chosen doses cannot rule that out. Verify the proof, signed contrasts, privacy constraints and production protocol before any filing.
