# Attention models for battery remaining useful life

## XJTU

| Task | Reference MAE | Lowest attention MAE |
|---|---:|---:|
| Early with current charge | 4.06 | 4.23 |
| Early using completed cycles | 4.09 | 4.28 |
| Rolling | 3.47 | 3.70 |
| Multi-protocol | 8.13 | 8.42 |

The temporal patch and channel Transformers used completed-cycle summaries. The early charge reference also uses information from the current charge, so the input budgets differ in that row. Both models preserved the battery folds and passed the prefix feature replay check. Retain the baseline for all four point forecasts. The channel blend increased coverage for the ten-cycle band from 68.18% to 70.45% for early charge and from 70.45% to 75.00% for early completed history. [XJTU metrics](xjtu/metrics.csv)

## Zero-shot archive transfer

| Archive | Reference ensemble MAE | Fixed attention blend MAE |
|---|---:|---:|
| MICH_EXP | 16.27 | 10.79 |
| SNL | 180.53 | 184.12 |
| Stanford | 169.55 | 130.25 |
| MATR | 161.25 | 133.84 |
| ISU_ILCC | 71.60 | 62.81 |
| NA-ion | 28.66 | 28.40 |

The fixed blend gives 25% weight to the mean of two capacity-history Transformers trained on 111 source batteries. MATR, ISU_ILCC and NA-ion use the existing frozen evaluation manifests. The MATR landmarks Transformer alone scored 100.87 cycles. Retain the ensemble for SNL based on average error. The NA-ion blend lowered MAE by 0.26 cycles and reduced ten-cycle coverage from 31.63% to 26.03%. [Archive metrics](archive/metrics.csv)

## Stanford_2 with supervised adaptation

The full causal-attention blend reduced battery MAE from 52.65 to 52.61 cycles. Its cycle-50 MAE rose from 87.18 to 87.26, maximum error rose from 601.28 to 627.22, and ten-cycle coverage fell from 9.38% to 9.00%. The original supervised correction remains the better overall choice on this comparison. Each rotation used 19 labeled target batteries for fitting and disjoint query batteries. [Stanford_2 metrics](../lifeguard_transformer42_external/scores.csv)

All errors are in cycles. Absolute errors are averaged within each battery and then equally across batteries. XJTU and Stanford_2 were previously examined during development. See [evaluation protocol](protocol.md) for the reference definitions.

A second blend selected its weight by leaving one source archive out at a time. That validation selected 95% attention. On the six target archives it lowered MAE relative to the reference ensemble only on MATR, where it scored 103.67 cycles. The larger weight was less consistent across target archives. [Source weight validation](archive/source_blend_validation.csv)

## Stanford_2 zero-shot

An eight-update causal attention model trained only on Stanford scored 113.75 cycles versus 66.87 for the source stack. Model weighting used whole-cell source validation and assigned zero weight to attention. The resulting blend matched the stack. [Zero-shot metrics](../lifeguard_transformer42_external/zero_shot_scores.csv)

## XJTU kernel attention follow-up

Nested whole-battery validation selected the kernel settings using training cells. The charge-aware blend scored 4.15 cycles for early RUL, 4.21 for early completed history, and 3.70 for rolling RUL. Multi-protocol MAE moved from 8.135 to 8.127 cycles, while the maximum error moved from 39.92 to 40.85 and ten-cycle coverage fell from 56.52% to 55.07%. Retain the existing XJTU forecasts. [Kernel attention metrics](xjtu_kernel/metrics.csv)

## Paired battery audit

The paired audit resamples batteries with replacement and reports the 2.5th and 97.5th percentiles of the change in MAE over 10,000 draws. These ranges describe variation across the evaluated batteries with fitted predictions held fixed. They do not include training uncertainty or adjust for repeated comparisons.

The fixed blend reduced MAE on 84 of 85 MATR batteries and 35 of 38 Stanford batteries. It also improved 36 of 43 SNL batteries, but the mean increased by 3.59 cycles. The matched SNL range was −7.30 to +17.13 cycles. For XJTU multi-protocol and Stanford_2 supervised adaptation, the paired ranges also spanned zero. [Paired battery audit](paired_attention_audit.csv)

## Attention weights by forecast age

An age-dependent blend used only leave-one-source-archive-out forecasts to set its weights. It improved MATR to 96.68 cycles and Stanford to 129.15 cycles. It increased SNL MAE to 243.82 even as cycle-50 MAE improved from 602.44 to 523.89. ISU_ILCC improved against the reference ensemble, with a smaller gain than the fixed blend. MICH_EXP and NA-ion both worsened against the reference. The age-dependent weights remain a development candidate for MATR and Stanford. [Metrics](archive/metrics.csv) and [source validation](archive/source_age_blend_validation.csv)

The five SNL batteries with the largest MAE increases under the age-dependent blend were LFP cells with observed lifetimes of 2,325 to 3,824 cycles. Their MAE increases ranged from 396 to 823 cycles per battery. This is a retrospective failure analysis. It suggests testing whether source training spans the longer LFP lifetimes before retraining or selecting a transfer model.

## Charge-curve landmark attention on XJTU

A separate model compared charge capacity in voltage bands across cycles. It selected kernel settings and same-protocol support within training folds. Its blend reduced multi-protocol MAE from 8.135 to 8.020 cycles. The maximum increased from 39.92 to 40.03 cycles and ten-cycle coverage fell from 56.52% to 55.80%. Early charge, completed history and rolling MAE were 4.128, 4.168 and 3.627 cycles against references of 4.061, 4.090 and 3.471. [Landmark metrics](xjtu_landmark/metrics.csv)

The landmark blend lowered multi-protocol MAE on 25 of 46 batteries. R2.5 moved from 11.42 to 11.19 cycles and R3 from 18.79 to 18.72. Four of eight batteries improved in each group. Maximum error rose in every protocol, and each protocol's paired battery bootstrap range included zero. [Protocol audit](xjtu_landmark/protocol_audit.csv)

## Adding MATR to the training archives

Adding 88 labeled MATR batteries expanded the source pool from 111 to 199 batteries. The experiment kept the original SNL and Stanford query batteries and used zero target labels. MATR lifetimes spanned 147–1,081 cycles, leaving the long SNL lifetimes of up to 3,824 cycles outside the added archive's range.

The expanded ensemble and its attention blend scored 137.12 and 117.82 cycles on Stanford, compared with 169.55 for the original ensemble. On SNL they scored 205.22 and 210.29, compared with 180.53 for the original ensemble. Adding these LFP batteries did not resolve the SNL regression. [Expanded training metrics](archive/expanded_lfp/metrics.csv)

Splitting SNL retrospectively at MATR's maximum observed lifetime of 1,081 cycles shows where the fixed blend failed. MAE fell from 93.51 to 82.98 cycles across the 37 shorter-lived cells and rose from 717.13 to 807.80 across the six longer-lived cells. Lifetime is known only after end of life, so this split is for diagnosis. The 77 cached HUST batteries did not cross 80% of nominal capacity. Their ending cycles can support right-censoring, while their end-of-record ages cannot be treated as measured events. [Lifetime audit](archive/snl_lifetime_audit.csv)

## Training with censored HUST records

The same 43 SNL batteries and 3,057 forecast issues were evaluated after training with 76 continuous HUST histories. Their last measured cycles spanned 1,142–2,689 and all remained above the nominal-capacity endpoint. Training applied a one-sided lower-bound loss. HUST chemistry was unverified in the local cache.

The censor-aware blend had an MAE of 182.86 cycles, compared with 180.53 for the original ensemble and 184.12 for the earlier attention blend. Against the original ensemble, cycle-50 MAE decreased from 602.44 to 578.94 and ten-cycle coverage rose from 5.98% to 9.88%. Adding censored HUST to the MATR-expanded model reduced SNL rolling MAE from 210.29 to 208.04 cycles. [Censor-aware metrics](archive/censored_hust/metrics.csv)

The largest XJTU landmark errors were persistent across forecast ages. The existing estimate was 36–40 cycles high for R3 battery 3 and 37–38 cycles low for R2.5 battery 8 at cycles 50, 100 and 150. At cycle 50, two R3 batteries that both reached EOL at cycle 667 received forecasts about 39 cycles below and 40 cycles above that endpoint. Protocol-wide adjustments would act in the same direction on both. Each of R3 and R2.5 has eight eligible batteries and no unused cohort in the local XJTU archive.

## Survival likelihood for HUST transfer

A survival Transformer used the probability of an observed end-of-life cycle for 111 source batteries and the probability of surviving past the final measured cycle for 76 censored HUST batteries. The fixed 25% blend scored 182.71 cycles on the same SNL forecasts. The earlier one-sided blend scored 182.86 and the original ensemble scored 180.53. Against the original ensemble, the survival blend reduced cycle-50 MAE from 602.44 to 571.16 and maximum error from 3,657.73 to 3,598.86. Ten-cycle coverage rose from 5.98% to 9.37%. [Survival metrics](archive/survival_hust/metrics.csv)

## Follow-up paired audit and data inventory

Across the newer experiments, 84 of 85 MATR batteries and 33 of 38 Stanford batteries improved. The paired bootstrap ranges for the MAE changes were −74.40 to −55.33 cycles on MATR and −24.18 to −13.86 on Stanford against its ensemble trained on the same expanded source data. The corresponding ranges were −0.39 to +0.16 for XJTU multi-protocol and −6.36 to +12.87 for SNL. These intervals hold the fitted forecasts fixed and are descriptive of the existing cohorts. [Paired audit](followup_paired_audit.csv)

The local XJTU records and archive contain the same eight R3 and eight R2.5 batteries. All 16 already appear in the landmark prediction table. The remaining local archives contain no additional records with matching R3 or R2.5 identifiers. Independent confirmation needs fresh cells cycled under matching protocols with observed end of life.
