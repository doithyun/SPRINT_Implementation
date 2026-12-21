# SPRINT Implementation

**Reproduction and research extensions for LLM-enhanced session-based recommendation.**

An independent undergraduate research project based on *SPRINT: Scalable and Predictive Intent Refinement for LLM-Enhanced Session-based Recommendation* (Lee et al., SIGIR 2026). The project reproduces SASRec and SPRINT on Beauty and investigates which components contribute to ranking performance, how performance varies with session length, and whether learned intent gates actually use predicted intents.

## Research contributions

| Study | Scope |
| --- | --- |
| Reproduction | Five-seed SASRec and SPRINT comparison using the authors' supplied preprocessed inputs |
| Ablation | Self-enrichment, neighbor-enrichment, collaborative enrichment, intent fusion, hard negatives |
| Session length | Full-catalog evaluation of short (1–3), medium (4–6), and long (7+) input sessions |
| Adaptive fusion | Global, length-dependent, confidence-dependent, and joint gates on the original residual |
| Intent-only fusion | Move the gate inside the residual to isolate predicted intent guidance, plus backbone-only and self-enrichment controls |
| Mechanism diagnosis | Measure active intent counts, guidance norms, and ranking changes under a same-checkpoint zero-guidance counterfactual |

## Results

Beauty test set, seeds 0–4, mean ± sample standard deviation (%). Higher is better.

| Variant | HR@20 | NDCG@20 |
| --- | ---: | ---: |
| A0 SASRec | 6.24 ± 1.49 | 2.74 ± 0.62 |
| A1 Full SPRINT | 6.75 ± 0.97 | 2.80 ± 0.52 |
| A2 w/o Self | 6.84 ± 0.97 | **2.98 ± 0.44** |
| A3 w/o Neighbor | 6.97 ± 0.83 | 2.78 ± 0.39 |
| A4 w/o Collaborative | 6.58 ± 0.62 | 2.78 ± 0.41 |
| A5 w/o Intent Fusion | 5.29 ± 1.83 | 2.20 ± 0.62 |
| A6 w/o Hard Negative | 6.02 ± 2.00 | 2.40 ± 0.88 |
| B1 Global | 6.62 ± 1.58 | 2.66 ± 0.73 |
| B2 Length | 6.92 ± 0.93 | 2.79 ± 0.65 |
| B3 Confidence | 6.49 ± 1.27 | 2.70 ± 0.76 |
| B4 Length + Confidence | 6.37 ± 1.15 | 2.59 ± 0.62 |
| C0 Backbone Residual | 6.41 ± 0.95 | 2.70 ± 0.54 |
| C1 B2 w/o Self | 6.41 ± 0.90 | 2.67 ± 0.25 |
| C2 Intent-only Global | 6.97 ± 1.28 | 2.71 ± 0.56 |
| C3 Intent-only Length | **7.18 ± 0.84** | 2.94 ± 0.46 |
| C4 Intent-only Confidence | 7.01 ± 0.98 | 2.73 ± 0.56 |
| C5 Intent-only Length + Confidence | 6.71 ± 1.34 | 2.72 ± 0.42 |

C3 achieved the highest observed mean test HR@20 (+6.4% relative to Full SPRINT). A2 achieved the highest mean NDCG@20. C5 was the validation-selected C-family candidate among C1–C5, so the C3 test result is exploratory. These five-seed measurements do not establish statistically significant improvement.

The activation diagnosis found zero selected predicted intents and zero ranking changes when predicted guidance was set to zero, across 27,900 model–seed–session evaluations (12 variants × 5 seeds × 465 sessions). This suggests that the observed improvements warrant investigation of the backbone residual and training-time intent supervision. The same test sessions were reused, and the finding is specific to the evaluated checkpoints.

See [results and interpretation](results/README.md) for session-length results, experimental definitions and limitations.

## Reproduce the experiments

The notebooks depend on the official implementation at [commit 44ea972](https://github.com/Gyu-Seok-Lee/SPRINT_SIGIR26/tree/44ea9720df0784ca3b1c2a901a2767835a57e039). Original model code, datasets, embeddings and checkpoints are obtained separately from the authors. The original implementation is used by the runners; the fusion experiments replace only the feature combination at runtime through an explicitly checked adapter.

1. Clone this repository and the official repository.

   ```bash
   git clone https://github.com/doithyun/SPRINT_Implementation.git
   git clone https://github.com/Gyu-Seok-Lee/SPRINT_SIGIR26.git
   cd SPRINT_SIGIR26
   git checkout 44ea9720df0784ca3b1c2a901a2767835a57e039
   cd ../SPRINT_Implementation
   python reproduction/package_source.py ../SPRINT_SIGIR26
   ```

2. Upload the generated **private input bundle** `reproduction_upload.zip` to Google Drive under `MyDrive/SPRINT_reproduction/`. Open the notebooks in Colab with a T4 GPU and mount Drive. Python 3.10 and PyTorch 2.5.1 are configured within the notebooks.
3. Run [00_reproduction](notebooks/00_reproduction.ipynb), set `RUN_FIVE_SEEDS = True` after the seed-0 check, and record the resulting run ID.
4. Set `PREVIOUS_RUN` in each follow-up notebook to that run ID. Run the following notebooks in order, preserving earlier checkpoints and output folders.

| Notebook | Role |
| --- | --- |
| [01_ablation_session_length](notebooks/01_ablation_session_length.ipynb) | A0–A6, component and length analysis |
| [02_adaptive_fusion](notebooks/02_adaptive_fusion.ipynb) | B1–B4, residual gating |
| [03_intent_only_fusion](notebooks/03_intent_only_fusion.ipynb) | C0–C5, intent-only gating and counterfactual diagnosis |

The earlier Colab runs produced the reported metrics; the publication versions have configurable inputs and runtime adapters, and have received static checks but have not been rerun on a GPU. The original run's baseline reference values are retained in notebook 01 for comparison. Checkpoint and dataset hashes are validated throughout the follow-up studies.

## Attribution

The paper, SPRINT architecture, original model and data artifacts are credited to Lee et al. The independent contributions here are the reproduction workflow, ablation protocol, session-level evaluation, gating extensions, diagnostic experiments and analysis.

- Original paper: [DOI 10.1145/3805712.3809756](https://doi.org/10.1145/3805712.3809756)
- Official repository: [Gyu-Seok-Lee/SPRINT_SIGIR26](https://github.com/Gyu-Seok-Lee/SPRINT_SIGIR26)

```bibtex
@inproceedings{lee2026sprint,
  author = {Lee, Gyuseok and Kweon, Wonbin and Yue, Zhenrui and Liu, Yaokun
            and Liu, Yifan and Yoon, Susik and Wang, Dong and Kang, SeongKu},
  title = {SPRINT: Scalable and Predictive Intent Refinement for LLM-Enhanced Session-based Recommendation},
  booktitle = {Proceedings of the 49th International ACM SIGIR Conference on
               Research and Development in Information Retrieval},
  year = {2026},
  pages = {902--912},
  doi = {10.1145/3805712.3809756}
}
```
