# C6 Scalar Adam Nonstationarity Probe

Run ID: `C6_scalar_adam_nonstationarity_confirm_20260501T030327Z`
Command: `uv run python research/cycle-scalar-adam-nonstationarity/scalar_adam_nonstationarity_probe.py --run-id C6_scalar_adam_nonstationarity_confirm_20260501T030327Z --seeds 0,1,2,3,4,5,6,7,8,9 --steps 240 --switch-step 100 --device cpu`

## Setup

- Dataset: local `sklearn.datasets.load_digits`, stratified split, 64 input pixels, 10 classes.
- Nonstationarity: fixed seed-dependent label permutation starts at optimizer step 100.
- Controls: Adam, linear warmup, oracle/scheduled reset at the switch, and a seed-deterministic random reset control.
- Seeds: `0,1,2,3,4,5,6,7,8,9`.
- Device: `cpu`; max RSS observed by process: 777.2 MB; peak GPU memory: n/a GB.
- Steps per run: 240; detector calibration uses steps 8-39.
- Threshold rule: median + 4 * 1.4826 * MAD from warmup statistic, with fixed minimum floors.
- Primary gate: post-switch early-loss AUC over the adaptation window; lower is better.
- Final harm A/W/S means meaningful final loss or accuracy harm versus Adam, warmup, or the best simple control.

## Aggregate Metrics

| variant | post-switch AUC | early AUC | final loss | final acc | triggers | latency | false pre | trigger rate | gain vs Adam | gain vs warmup | final harm A/W/S | nonfinite | wall sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| adam | 1.589 | 1.0769 | 0.182363 | 0.944847 | 0 | n/a | 0 | 0 | 0 | -0.0231472 | False/True/True | 0 | 0.102672 |
| adam_linear_warmup | 1.55305 | 1.57999 | 0.175327 | 0.949025 | 0 | n/a | 0 | 0 | 0.0226235 | 0 | False/False/True | 0 | 0.101269 |
| oracle_reset_at_switch | 1.39378 | 1.0769 | 0.175866 | 0.946518 | 1 | 0 | 0 | 0.00416667 | 0.122854 | 0.102551 | False/False/True | 0 | 0.101543 |
| scheduled_reset_at_switch | 1.39378 | 1.0769 | 0.175866 | 0.946518 | 1 | 0 | 0 | 0.00416667 | 0.122854 | 0.102551 | False/False/True | 0 | 0.102227 |
| random_reset_control | 1.5227 | 1.07719 | 0.156321 | 0.95376 | 1 | 69.125 | 0.2 | 0.00416667 | 0.0417243 | 0.0195429 | False/False/False | 0 | 0.101716 |
| innov_beta1_reset | 1.57621 | 1.07701 | 0.188737 | 0.945404 | 2.1 | 13.6 | 0.5 | 0.00875 | 0.00804756 | -0.0149133 | True/True/True | 0 | 0.101733 |
| vlag_beta2_floor | 1.60301 | 1.0769 | 0.181682 | 0.94429 | 1 | 0 | 0 | 0.00416667 | -0.0088167 | -0.0321679 | False/True/True | 0 | 0.101746 |
| loss_spike_reset | 1.39378 | 1.0769 | 0.175866 | 0.946518 | 1 | 0 | 0 | 0.00416667 | 0.122854 | 0.102551 | False/False/True | 0 | 0.101729 |

## Seed-Level Results

| seed | variant | post-switch AUC | final loss | final acc | triggers | latency | false pre | trigger rate | trigger steps | nonfinite | wall sec |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | adam | 1.87883 | 0.151191 | 0.952646 | 0 | n/a | 0 | 0 | `` | False | 0.112359 |
| 0 | adam_linear_warmup | 1.89079 | 0.145963 | 0.972145 | 0 | n/a | 0 | 0 | `` | False | 0.099528 |
| 0 | innov_beta1_reset | 1.85686 | 0.146701 | 0.969359 | 2 | 12 | 1 | 0.00833333 | `91,112` | False | 0.1006 |
| 0 | loss_spike_reset | 1.67058 | 0.143653 | 0.961003 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.100643 |
| 0 | oracle_reset_at_switch | 1.67058 | 0.143653 | 0.961003 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.100668 |
| 0 | random_reset_control | 1.51128 | 0.109881 | 0.972145 | 1 | 14 | 0 | 0.00416667 | `114` | False | 0.101091 |
| 0 | scheduled_reset_at_switch | 1.67058 | 0.143653 | 0.961003 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101211 |
| 0 | vlag_beta2_floor | 1.90624 | 0.152063 | 0.952646 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.100676 |
| 1 | adam | 1.22713 | 0.173748 | 0.94429 | 0 | n/a | 0 | 0 | `` | False | 0.101294 |
| 1 | adam_linear_warmup | 1.19146 | 0.153325 | 0.963788 | 0 | n/a | 0 | 0 | `` | False | 0.101336 |
| 1 | innov_beta1_reset | 1.25286 | 0.181173 | 0.941504 | 1 | 12 | 0 | 0.00416667 | `112` | False | 0.101045 |
| 1 | loss_spike_reset | 1.05922 | 0.16747 | 0.938719 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101581 |
| 1 | oracle_reset_at_switch | 1.05922 | 0.16747 | 0.938719 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101324 |
| 1 | random_reset_control | 1.22713 | 0.159821 | 0.955432 | 1 | 94 | 0 | 0.00416667 | `194` | False | 0.101527 |
| 1 | scheduled_reset_at_switch | 1.05922 | 0.16747 | 0.938719 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101077 |
| 1 | vlag_beta2_floor | 1.2354 | 0.173109 | 0.94429 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101348 |
| 2 | adam | 1.32148 | 0.194889 | 0.952646 | 0 | n/a | 0 | 0 | `` | False | 0.101039 |
| 2 | adam_linear_warmup | 1.27287 | 0.191987 | 0.947075 | 0 | n/a | 0 | 0 | `` | False | 0.101684 |
| 2 | innov_beta1_reset | 1.33418 | 0.194499 | 0.949861 | 2 | 14 | 0 | 0.00833333 | `114,189` | False | 0.101375 |
| 2 | loss_spike_reset | 1.18907 | 0.190642 | 0.955432 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101404 |
| 2 | oracle_reset_at_switch | 1.18907 | 0.190642 | 0.955432 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101624 |
| 2 | random_reset_control | 1.19838 | 0.168096 | 0.952646 | 1 | 7 | 0 | 0.00416667 | `107` | False | 0.101728 |
| 2 | scheduled_reset_at_switch | 1.18907 | 0.190642 | 0.955432 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101689 |
| 2 | vlag_beta2_floor | 1.34104 | 0.194566 | 0.955432 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101798 |
| 3 | adam | 1.50971 | 0.177645 | 0.94429 | 0 | n/a | 0 | 0 | `` | False | 0.102367 |
| 3 | adam_linear_warmup | 1.48398 | 0.181973 | 0.94429 | 0 | n/a | 0 | 0 | `` | False | 0.101685 |
| 3 | innov_beta1_reset | 1.53192 | 0.188143 | 0.938719 | 2 | 13 | 0 | 0.00833333 | `113,216` | False | 0.102793 |
| 3 | loss_spike_reset | 1.28271 | 0.173824 | 0.938719 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.102758 |
| 3 | oracle_reset_at_switch | 1.28271 | 0.173824 | 0.938719 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.102309 |
| 3 | random_reset_control | 1.50971 | 0.178887 | 0.94429 | 1 | 86 | 0 | 0.00416667 | `186` | False | 0.102142 |
| 3 | scheduled_reset_at_switch | 1.28271 | 0.173824 | 0.938719 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.109845 |
| 3 | vlag_beta2_floor | 1.51633 | 0.176023 | 0.94429 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.102713 |
| 4 | adam | 1.99859 | 0.255905 | 0.927577 | 0 | n/a | 0 | 0 | `` | False | 0.102071 |
| 4 | adam_linear_warmup | 1.98381 | 0.223165 | 0.935933 | 0 | n/a | 0 | 0 | `` | False | 0.100975 |
| 4 | innov_beta1_reset | 1.9713 | 0.229785 | 0.930362 | 2 | 13 | 0 | 0.00833333 | `113,238` | False | 0.10172 |
| 4 | loss_spike_reset | 1.77714 | 0.228928 | 0.927577 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.102142 |
| 4 | oracle_reset_at_switch | 1.77714 | 0.228928 | 0.927577 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101068 |
| 4 | random_reset_control | 1.99859 | 0.198751 | 0.941504 | 1 | 97 | 0 | 0.00416667 | `197` | False | 0.101013 |
| 4 | scheduled_reset_at_switch | 1.77714 | 0.228928 | 0.927577 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.100862 |
| 4 | vlag_beta2_floor | 2.017 | 0.258657 | 0.927577 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101251 |
| 5 | adam | 1.4958 | 0.129654 | 0.963788 | 0 | n/a | 0 | 0 | `` | False | 0.102434 |
| 5 | adam_linear_warmup | 1.4861 | 0.115693 | 0.969359 | 0 | n/a | 0 | 0 | `` | False | 0.101931 |
| 5 | innov_beta1_reset | 1.51117 | 0.159899 | 0.958217 | 4 | 16 | 2 | 0.0166667 | `69,90,116,216` | False | 0.102805 |
| 5 | loss_spike_reset | 1.28232 | 0.121552 | 0.966574 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.102585 |
| 5 | oracle_reset_at_switch | 1.28232 | 0.121552 | 0.966574 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.10265 |
| 5 | random_reset_control | 1.32115 | 0.112448 | 0.966574 | 1 | n/a | 1 | 0.00416667 | `89` | False | 0.102411 |
| 5 | scheduled_reset_at_switch | 1.28232 | 0.121552 | 0.966574 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.102128 |
| 5 | vlag_beta2_floor | 1.50321 | 0.128549 | 0.963788 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.102985 |
| 6 | adam | 1.19967 | 0.167959 | 0.952646 | 0 | n/a | 0 | 0 | `` | False | 0.101597 |
| 6 | adam_linear_warmup | 1.17693 | 0.17783 | 0.938719 | 0 | n/a | 0 | 0 | `` | False | 0.101481 |
| 6 | innov_beta1_reset | 1.21537 | 0.186372 | 0.947075 | 1 | 13 | 0 | 0.00416667 | `113` | False | 0.10304 |
| 6 | loss_spike_reset | 1.02418 | 0.162972 | 0.955432 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.102242 |
| 6 | oracle_reset_at_switch | 1.02418 | 0.162972 | 0.955432 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.102002 |
| 6 | random_reset_control | 1.20197 | 0.16738 | 0.949861 | 1 | n/a | 1 | 0.00416667 | `55` | False | 0.102673 |
| 6 | scheduled_reset_at_switch | 1.02418 | 0.162972 | 0.955432 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.102125 |
| 6 | vlag_beta2_floor | 1.20749 | 0.167367 | 0.949861 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.103092 |
| 7 | adam | 1.81453 | 0.217648 | 0.933148 | 0 | n/a | 0 | 0 | `` | False | 0.101762 |
| 7 | adam_linear_warmup | 1.75814 | 0.223347 | 0.933148 | 0 | n/a | 0 | 0 | `` | False | 0.101666 |
| 7 | innov_beta1_reset | 1.76227 | 0.216395 | 0.930362 | 2 | 17 | 1 | 0.00833333 | `85,117` | False | 0.101537 |
| 7 | loss_spike_reset | 1.58552 | 0.208263 | 0.938719 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101515 |
| 7 | oracle_reset_at_switch | 1.58552 | 0.208263 | 0.938719 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101815 |
| 7 | random_reset_control | 1.81453 | 0.165468 | 0.94429 | 1 | 68 | 0 | 0.00416667 | `168` | False | 0.10187 |
| 7 | scheduled_reset_at_switch | 1.58552 | 0.208263 | 0.938719 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101373 |
| 7 | vlag_beta2_floor | 1.82962 | 0.206734 | 0.930362 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101767 |
| 8 | adam | 1.87129 | 0.221723 | 0.922006 | 0 | n/a | 0 | 0 | `` | False | 0.100943 |
| 8 | adam_linear_warmup | 1.73323 | 0.194572 | 0.935933 | 0 | n/a | 0 | 0 | `` | False | 0.101215 |
| 8 | innov_beta1_reset | 1.77474 | 0.250293 | 0.927577 | 4 | 13 | 1 | 0.0166667 | `51,113,172,200` | False | 0.101229 |
| 8 | loss_spike_reset | 1.67965 | 0.220247 | 0.930362 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101074 |
| 8 | oracle_reset_at_switch | 1.67965 | 0.220247 | 0.930362 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101028 |
| 8 | random_reset_control | 1.87129 | 0.18426 | 0.94429 | 1 | 72 | 0 | 0.00416667 | `172` | False | 0.101242 |
| 8 | scheduled_reset_at_switch | 1.67965 | 0.220247 | 0.930362 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.100608 |
| 8 | vlag_beta2_floor | 1.88917 | 0.223636 | 0.91922 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.100887 |
| 9 | adam | 1.57292 | 0.133273 | 0.955432 | 0 | n/a | 0 | 0 | `` | False | 0.100854 |
| 9 | adam_linear_warmup | 1.55316 | 0.14542 | 0.949861 | 0 | n/a | 0 | 0 | `` | False | 0.101192 |
| 9 | innov_beta1_reset | 1.55142 | 0.134113 | 0.961003 | 1 | 13 | 0 | 0.00416667 | `113` | False | 0.101181 |
| 9 | loss_spike_reset | 1.38743 | 0.141106 | 0.952646 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101346 |
| 9 | oracle_reset_at_switch | 1.38743 | 0.141106 | 0.952646 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.100944 |
| 9 | random_reset_control | 1.57292 | 0.118217 | 0.966574 | 1 | 115 | 0 | 0.00416667 | `215` | False | 0.101469 |
| 9 | scheduled_reset_at_switch | 1.38743 | 0.141106 | 0.952646 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.101346 |
| 9 | vlag_beta2_floor | 1.58455 | 0.136118 | 0.955432 | 1 | 0 | 0 | 0.00416667 | `100` | False | 0.100938 |

## Decision

Recommendation: **stop**.

loss_spike_reset did not clear the strict decision rule: gain vs Adam=0.122854, gain vs warmup=0.102551, final-harm flags adam/warmup/simple=False/False/True, matched switch-reset controls=oracle_reset_at_switch, scheduled_reset_at_switch, nonfinite=0.

This is a bounded CPU confirmatory probe, not a convergence claim. It can justify only the next local step.

## Artifacts

- Script: `/workspace/research/cycle-scalar-adam-nonstationarity/scalar_adam_nonstationarity_probe.py`
- Results JSON: `/workspace/research/cycle-scalar-adam-nonstationarity/logs/C6_scalar_adam_nonstationarity_confirm_20260501T030327Z_results.json`
- Aggregate CSV: `/workspace/research/cycle-scalar-adam-nonstationarity/logs/C6_scalar_adam_nonstationarity_confirm_20260501T030327Z_aggregate.csv`
- JSONL log: `/workspace/research/cycle-scalar-adam-nonstationarity/logs/C6_scalar_adam_nonstationarity_confirm_20260501T030327Z.jsonl`
- Main report: `/workspace/reports/C6_scalar_adam_nonstationarity.md`
- Total measured training/eval wall time across variants: 8.15 sec.
- Artifact size for JSON/CSV/log: 352693 bytes.
