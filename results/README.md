# Experimental results

## Protocol

Beauty, SASRec backbone, no item semantic embedding, seeds 0–4, full-catalog ranking with the official evaluator. The target item and padding are excluded from the input length. All new variants use the same seed's warm-up backbone. Selection is based on validation HR@20 with the official early-stopping rule. The A0 baseline follows the official configuration, including the provided hard samples.

## Variants

- A0: backbone baseline; A1: full SPRINT.
- A2 and A3 disable self and neighboring-session intent enrichment respectively; A4 disables both.
- A5 bypasses the intent-guided residual while preserving predictor supervision and dropout RNG calls; A6 removes the hard negatives.
- B1–B4 scale the entire residual: H + α Dropout(LayerNorm(G + last)).
- C0 retains only the backbone residual with G set to zero. C1 is B2 without self-enrichment. C2–C5 scale only the intent guidance before normalization: H + Dropout(LayerNorm(αG + last)).
- The learned α = 2 sigmoid(z) starts at 1. Global, length, confidence and joint versions differ in their gate inputs. Confidence uses the detached mean sigmoid of the top five predicted intent logits.

## Length analysis

Mean HR@20 and NDCG@20 (%) across five seeds. The 465 test sessions are partitioned into three disjoint groups.

| Length | Sessions | A0 HR | A1 HR | C3 HR | A0 NDCG | A1 NDCG | C3 NDCG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–3 | 345 | 7.59 | 7.30 | 7.94 | 3.34 | 2.77 | 2.96 |
| 4–6 | 95 | 1.68 | 5.26 | 4.84 | 0.74 | 2.54 | 2.51 |
| 7+ | 25 | 4.80 | 4.80 | 5.60 | 2.14 | 4.21 | 4.29 |

The short-session hypothesis was not supported by the A0/A1 contrast in this experiment. The medium group exhibited a larger observed gain. The 7+ group is small, so its estimates are especially sensitive to individual sessions.

## Mechanism diagnosis

The official intent-attention implementation uses a sigmoid-score threshold of 0.5. The audited A1, A2, B1–B4 and C0–C5 checkpoints selected no predicted intents on the evaluated test sessions. Predicted G was zero and the same-checkpoint G=0 counterfactual produced identical target ranks. This isolates inference-time intent guidance. Teacher forcing, intent supervision and hard-negative training may still influence the learned weights. C0's performance relative to A5 motivates examining the normalized backbone residual as a contributor.

## Data provenance

- `reproduction_per_seed.csv` and `reproduction_comparison.csv` are retained from the original November reproduction results.
- `variant_summary.csv` contains rounded aggregate metrics recorded from the subsequent experiment analysis. The follow-up per-seed outputs, raw ranks and checkpoints are not bundled.
- The aggregate comparisons are descriptive across five seeds on the same test dataset. They cannot support claims of statistical significance or broad generalization to other datasets.
