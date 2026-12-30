# Data Dictionary & Provenance / Dicionário de Dados e Proveniência

> **Authors / Autores:** `<PREENCHER AUTORES>`  
> **Repository DOI:** `<DEFINIR DOI>` | **Dataverse DOI:** `<DEFINIR DATAVERSE DOI>`

---

## 1. Raw Dataset & Annotations / Conjunto Bruto e Anotações

### `ImagensSumpatiens/` (`306` files, `753.98 MB`)
- **`153` RGB images (`*.jpg`)**: Collected over `107` consecutive days (`2026-04-06` to `2026-07-22`, `53` distinct dates encoded in `YYYYMMDD_HHMMSS.jpg`) in a *SunPatiens* (*Impatiens* × *hybrida*) experimental bed under natural lighting and varied viewing angles.
  - Native resolutions: `2250×4000` (`9.0 MP`, `97` images), `3000×4000` (`12.0 MP`, `55` images), `4000×3000` (`12.0 MP`, `1` image).
- **`153` LabelMe JSON files (`*.json`)**: Closed vector polygons for the single crop class `sunpatiens` (`3,029` total polygons; `3–40` plants/image). All files have `imageData: null` and clean relative `imagePath` filenames (`0` personal/absolute paths).

### `outputs/auditoria_manual/` (Independent Weed Audit, $n = 40$)
- `manifesto_auditoria.csv` (`40` rows, `12` columns): Stratified sample (`14` `baixa`, `13` `media`, `13` `alta`), all marked `verificado_manual = 1`.
- `imagens_para_anotar/JSON/*.json` (`40` files, `7.30 MB`): Independent manual LabelMe polygons labeled `invasora` (`1,374` total polygons; `187` baixa, `405` media, `782` alta), drawn directly on raw RGB images without viewing $V$.
- `mascaras_manuais_real/*_weed_real.png` (`40` files, `1.30 MB`): Native-resolution binary weed ground-truth masks ($G_{\text{inv}}^{\text{real}}$, `0`/`255`).
- `paineis_auditoria/*_auditoria.jpg` (`40` files, `15.60 MB`): Side-by-side visual verification panels.

---

## 2. Deterministic Split, Stratification & Experiment Manifests

| File / Arquivo | Rows / Linhas | Description / Descrição |
| :--- | :---: | :--- |
| `Sumpatiens categorizada/relatorio_categorizacao_densidade_verde.csv` | `153` | Per-image weed-cover density $D_{\text{inv}}$ (%) and stratum (`baixa < 3%`, `media 3–7%`, `alta > 7%`). |
| `Sumpatiens categorizada/resumo_estatistico_categorias.json` | — | Summary statistics per stratum (`mean`, `std`, `median`, `IQR`, `min`, `max`, empirical tertiles). |
| `Sumpatiens_70_30/manifest_split_70_30.csv` | `153` | Exact assignment (`treino_efetivo`: 92, `val_calibracao`: 15, `teste_30`: 46) generated with `seed=42`. |
| `Sumpatiens_70_30/resumo_split_70_30.json` | — | Split summary verifying strict image-level disjointness and polygon counts. |
| `Sumpatiens_FewShot/manifest_fewshot_seeds.json` | — | Exact image IDs sampled for $K \in \{1,3,5,10,20\}$ across `seeds = [42,43,44,45,46]`. |
| `Sumpatiens_FewShot/manifest_fewshot_planta_unica.csv` | — | Selected single-plant crop bounding boxes (75th percentile area, non-truncated) and 15% margin crops. |
| `datasets_convertidos/resumo_conversao.json` | — | Summary of COCO, YOLO-seg, and binary PNG format conversions. |
| `cache_predicoes/indice_experimentos.csv` | `321` | Index of all experimental runs (model, regime, `k`, `seed`, latency, peak VRAM, SHA-256). |

---

## 3. Evaluation & Statistical Output Tables (`outputs/`)

| File / Arquivo | Rows | Cols | Description / Descrição |
| :--- | :---: | :---: | :--- |
| `outputs/parametros_v_calibrados.json` | — | — | Optimal HSV (`H∈[30,90], S≥25, V≥25`) & ExG (`τ=30.0`) parameters calibrated ONLY on `val_calibracao`. |
| `outputs/resumo_avaliacao.json` | — | — | Evaluation execution metadata and summary diagnostics. |
| `outputs/latencia_vram_sam31.csv` | `111` | `22` | Group A (SAM 3.1 & SAM 3) execution log, latency (`ms/image`), and peak VRAM (`MB`). |
| `outputs/treino_baselines_metricas.csv` | `210` | `22` | Groups B & C training/inference execution log, epochs, latency, and peak VRAM. |
| `outputs/metricas_por_imagem.csv` | `29,440` | `42` | Per-image crop & weed metrics across all runs, `teste_30` (`46` images), and `V ∈ {hsv, exg}`. |
| `outputs/metricas_por_experimento.csv` | `640` | `43` | Mean per-run metrics aggregated over `teste_30` for both `hsv` and `exg`. |
| `outputs/metricas_grupo_d_por_categoria.csv` | `1,920` | `43` | Disaggregated Group D metrics by infestation stratum (`baixa`, `media`, `alta`). |
| `outputs/curva_f1_iou.csv` | `12,800` | `17` | Instance F1, precision, and recall sweep across $\tau_{\text{IoU}} \in [0.50, 0.95]$ (step `0.05`). |
| `outputs/curva_tradeoff_confianca.csv` | `9,600` | `20` | Operational trade-off sweep (`Recall_cultura`, `L_{c->w}`, surrogate weed precision) vs. $\tau_{\text{conf}}$. |
| `outputs/decomposicao_erro.csv` | `38,400` | `30` | Exact orthogonal error decomposition ($\varepsilon_{\text{total}} = \varepsilon_{\text{cultura}} + \varepsilon_V - \varepsilon_{\text{inter}}$) on `n=40` audited images (`max_identity_err = 0.00e+00`). |
| `outputs/validacao_v_auditoria_manual.csv` | `120` | `12` | Oracle validation of $V_{\text{HSV}}$, $V_{\text{ExG}}$, and $V_{\text{SAM3.1}}$ vs. human weed truth (`40 × 3`). |
| `outputs/estatisticas/agregacao_sementes.csv` | `160` | `137` | 5-seed mean ± SD, median, IQR, and 95% stratified bootstrap CI ($B=10{,}000$) per config. |
| `outputs/estatisticas/agregacao_grupo_d_estatisticas.csv` | `480` | `137` | Same 5-seed & bootstrap aggregations disaggregated by infestation stratum (`160 × 3`). |
| `outputs/estatisticas/comparacoes_pareadas_wilcoxon.csv` | `6,660` | `18` | Paired two-sided Wilcoxon tests, Holm–Bonferroni $p_{\text{Holm}}$, Cohen's $d_z$, and rank-biserial $r_{\text{rb}}$. |
| `outputs/estatisticas/agregacao_decomposicao_erro.csv` | `960` | `73` | Aggregated orthogonal error decomposition across seeds, methods $V$, and strata. |
| `outputs/estatisticas/resumo_validacao_v_auditoria.csv` | `12` | `39` | Summary oracle validation of $V$ (`3` methods × `4` scopes: global + `3` strata). |
| `outputs/estatisticas/wilcoxon_auditoria_v.csv` | `21` | `14` | Paired Wilcoxon + Holm–Bonferroni comparisons among $V_{\text{HSV}}$, $V_{\text{ExG}}$, and $V_{\text{SAM3.1}}$. |
| `outputs/estatisticas/resumo_estatistico.json` | — | — | Global statistical pipeline metadata and summary counters. |

---

## 4. Publication Figures (`outputs/figuras/{ptbr,en}/`, 300 DPI PNG)

Both Portuguese (`ptbr/`) and English (`en/`) versions are included with identical data (Okabe–Ito colorblind-safe palette):

| Filename | Manuscript Figure | Content |
| :--- | :--- | :--- |
| `fig1_curvas_aprendizado_K.png` | Fig. 2 | Learning curves vs. annotated exemplars $K$ with 95% bootstrap CI bands |
| `fig2_sensibilidade_iou.png` | Fig. 4 | Instance F1 sensitivity to IoU threshold ($\tau_{\text{IoU}} \in [0.50, 0.95]$) |
| `fig3_tradeoff_recall_precisao_invasora.png` | Fig. 5 | Crop recall vs. surrogate weed precision trade-off ($\tau_{\text{conf}}$) |
| `fig4_pareto_acuracia_latencia.png` | Fig. 6 | Pareto frontier: Recall vs. latency (`ms/image`) & peak VRAM (`MB`) |
| `fig5_grupo_d_estratos.png` | Fig. 3 | Group D performance disaggregated by infestation stratum (`baixa`/`media`/`alta`) |
| `fig6_qualitativo_melhor_resultado.png` | Fig. 8 | Qualitative semantic exclusion overlay (SAM 3.1 FS $K=3$) |
| `fig7_exemplares_fewshot_planta_unica.png` | Fig. 1 | Paired single-plant few-shot protocol (`cena_isolada` vs. `planta_unica`) |
| `fig8_auditoria_manual_decomposicao.png` | Fig. 7 | Independent manual weed audit ($n=40$): orthogonal error decomposition & oracle $V$ |

> **Note:** Figure numbering in the manuscript PDF follows order of appearance in LaTeX (`fig7` appears first as Fig. 1, `fig1` as Fig. 2, etc.); filenames match the script outputs in `fontes/estatistica_e_figuras.py`.
