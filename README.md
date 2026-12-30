# Few-Shot SAM 3.1 Segmentation with Semantic Exclusion for Weed Identification in *SunPatiens* (*Impatiens* × *hybrida*)

**Segmentação *Few-Shot* Baseada no SAM 3.1 com Exclusão Semântica para Identificação de Plantas Invasoras em Cultivo de *SunPatiens* (*Impatiens* × *hybrida*)**

---

[![Paper DOI](https://img.shields.io/badge/Paper%20DOI-%3CDEFINIR%20ARTIGO%20DOI%3E-blue)](#how-to-cite--como-citar)
[![Repository DOI](https://img.shields.io/badge/Repository%20DOI-%3CDEFINIR%20DOI%3E-green)](#how-to-cite--como-citar)
[![Dataverse DOI](https://img.shields.io/badge/Dataverse%20DOI-%3CDEFINIR%20DATAVERSE%20DOI%3E-orange)](#dataverse-archival--arquivamento-no-dataverse)
[![Code License](https://img.shields.io/badge/Code-MIT-lightgrey)](LICENSE)
[![Data License](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.13.2-blue)](fontes/requirements.txt)

---

## Authors & Affiliations / Autores e Afiliações

| # | Name / Nome | ORCID | Affiliation / Afiliação | Email | Role / Papel |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | João Paulo Gianasi | `<ORCID AUTOR 1>` | Laboratório de Instrumentação e Controle (LIC), Faculdade de Engenharia Agrícola, Universidade Estadual de Campinas (UNICAMP), Campinas, São Paulo, Brasil | j237556@dac.unicamp.br | Corresponding author / Autor correspondente |
| 2 | Dirson Rodrigues Manhaussane | `<ORCID AUTOR 2>` | Laboratório de Instrumentação e Controle (LIC), Faculdade de Engenharia Agrícola, Universidade Estadual de Campinas (UNICAMP), Campinas, São Paulo, Brasil | d188158@dac.unicamp.br | Co-author / Coautor |
| 3 | Vandeir Aniceto Pinheiro | `<ORCID AUTOR 3>` | Laboratório de Instrumentação e Controle (LIC), Faculdade de Engenharia Agrícola, Universidade Estadual de Campinas (UNICAMP), Campinas, São Paulo, Brasil | v299591@dac.unicamp.br | Co-author / Coautor |
| 4 | Artur Vitório Andrade Santos | `<ORCID AUTOR 4>` | Laboratório de Instrumentação e Controle (LIC), Faculdade de Engenharia Agrícola, Universidade Estadual de Campinas (UNICAMP), Campinas, São Paulo, Brasil | artur.santos@feagri.unicamp.br | Co-author / Coautor |
| 5 | Eduardo Fernandes Nunes | `<ORCID AUTOR 5>` | Laboratório de Instrumentação e Controle (LIC), Faculdade de Engenharia Agrícola, Universidade Estadual de Campinas (UNICAMP), Campinas, São Paulo, Brasil | eduardo.nunes@feagri.unicamp.br | Co-author / Coautor |
| 6 | Daniel Albiero | `<ORCID AUTOR 6>` | Laboratório de Instrumentação e Controle (LIC), Faculdade de Engenharia Agrícola, Universidade Estadual de Campinas (UNICAMP), Campinas, São Paulo, Brasil | daniel.albiero@feagri.unicamp.br | Co-author / Coautor |
| 7 | Angel Pontin Garcia | `<ORCID AUTOR 7>` | Laboratório de Instrumentação e Controle (LIC), Faculdade de Engenharia Agrícola, Universidade Estadual de Campinas (UNICAMP), Campinas, São Paulo, Brasil | angel.garcia@feagri.unicamp.br | Co-author / Coautor |

> **Publication Identifiers (to be filled upon deposit) / Identificadores de Publicação (preencher após depósito):**
> - **Manuscript DOI / DOI do Artigo:** `<DEFINIR ARTIGO DOI>`
> - **GitHub / Zenodo Code DOI:** `<DEFINIR DOI>`
> - **Dataverse Dataset DOI:** `<DEFINIR DATAVERSE DOI>`
> - **GitHub Repository URL:** https://github.com/EngenheiroAgricola/SunPatiens-dataset
> - **Target Journal / Periódico:** `<DEFINIR PERIÓDICO>`

---

## [EN] Scientific Overview | [PT-BR] Visão Geral Científica

**[EN]** Controlling weeds in ornamental *SunPatiens* (*Impatiens* × *hybrida*) suffers from scarce selective herbicides and high floristic diversity, making closed-set supervised detectors reliant on hundreds of labeled weed images impractical. This repository provides the code, dataset, and figures for the manuscript evaluating **semantic exclusion** ($M_{\text{weed}} = V \setminus M_{\text{crop}}$): only the cultivated *SunPatiens* crop is segmented using a Promptable Concept Segmentation (PCS) foundation model (**SAM 3.1** / **SAM 3**) in zero-shot and few-shot regimes ($K \in \{1, 3, 5, 10, 20\}$ single-plant exemplars), while external green vegetation ($V$) defines weed targets for mechanical removal or spot-spraying.

**[PT-BR]** O controle de plantas invasoras em cultivos ornamentais de *SunPatiens* (*Impatiens* × *hybrida*) enfrenta escassez de herbicidas seletivos e elevada diversidade florística, inviabilizando detectores supervisionados de conjunto fechado dependentes de centenas de imagens rotuladas por espécie daninha. Este repositório reúne o código, os dados e as figuras do manuscrito sobre **exclusão semântica** ($M_{\text{invasora}} = V \setminus M_{\text{cultura}}$): apenas a cultura *SunPatiens* é segmentada por um modelo fundacional promptável por conceito (**SAM 3.1** / **SAM 3**) nos regimes *zero-shot* e *few-shot* ($K \in \{1, 3, 5, 10, 20\}$ exemplares de planta única), enquanto a vegetação verde externa ($V$) delimita os alvos para remoção mecânica ou pulverização localizada.

### Key Verified Experimental Results / Principais Resultados Experimentais Verificados

- **Dataset / Conjunto de dados:** $N = 153$ high-resolution RGB images (`9–12 MP`) collected over `107` consecutive days (`53` dates), with `3,029` manual `sunpatiens` crop polygons (disjoint stratified 70/30 split: `92` `treino_efetivo` / `15` `val_calibracao` / `46` `teste_30`).
- **Experimental scale / Escala experimental:** `320` GPU runs (single NVIDIA RTX 4050 Laptop, `6 GB` VRAM), `160` aggregated model/regime configurations (`5` seeds), and `6,660` paired two-sided Wilcoxon signed-rank tests with Holm–Bonferroni correction ($B = 10{,}000$ stratified bootstrap).
- **SAM 3.1 Zero-Shot ($T$, `"sunpatiens plant"`):** Crop Recall = **`0.9407`**, Dice = **`0.8933`**, IoU = **`0.8286`**, BF1 = **`0.7121`**, Leakage $\mathcal{L}_{c\to w}$ = **`4.87%`**.
- **SAM 3.1 Few-Shot ($I$, $K=3$ single-plant exemplars):** Crop Recall = **`0.9634 ± 0.0066`**, Leakage $\mathcal{L}_{c\to w}$ = **`2.50%`** (statistically equivalent to full supervision, `yolo11s-seg` Full, $n=92$: `0.9582`, $p_{\text{Holm}} = 1.00$, and above classical few-shot baselines; $K=1$: `0.9316` vs. `0.4375` YOLO11s-seg, $p_{\text{Holm}} < 0.0001$).
- **Independent Manual Weed Audit ($n = 40$ images, `1,374` `invasora` polygons):** Exact orthogonal error decomposition ($\varepsilon_{\text{total}} = \varepsilon_{\text{cultura}} + \varepsilon_V - \varepsilon_{\text{inter}}$, `max_identity_err = 0.00e+00`) shows that **`56.7%–62.4%`** of SAM 3.1's net error stems from the chromatic vegetation filter $V_{\text{HSV}}$ ($\varepsilon_V = 3.484\%$, `85.4%` substrate/moss false positives), reduced by $V_{\text{ExG}}$ (`2.811%`) and $V_{\text{SAM3.1}}$ (`2.867%`, $p_{\text{Holm}} \le 0.0002$).

---

## Repository Structure / Estrutura do Repositório

```text
.
├── README.md                          # [EN/PT-BR] Overview, results, citation & quick start
├── REPRODUCIBILITY.md                 # [EN/PT-BR] Detailed Track A (CPU) & Track B (GPU) protocols
├── DATA_DICTIONARY.md                 # [EN/PT-BR] Exact schemas & column definitions for all CSV/JSON
├── CITATION.cff                       # Machine-readable citation metadata (CFF 1.2.0)
├── LICENSE                            # Dual license (MIT code + CC BY 4.0 data + Meta SAM notice)
├── .env.example                       # Environment variable template (NO real tokens!)
├── .gitignore                         # Excludes secrets, caches, checkpoints & duplicate images
├── .gitattributes                     # LF normalization & binary rules (optional Git LFS note)
│
├── fontes/                            # Bilingual [EN/PT-BR] documented Python pipeline & configs
│   ├── config_experimento.yaml        # Central experiment configuration (relative paths only)
│   ├── requirements.txt               # Verified Python dependencies
│   ├── categorizar_densidade_verde.py # Step 1: Weed-density stratification (D_inv)
│   ├── preparar_splits_e_fewshot.py   # Step 2: Disjoint 70/30 split & single-plant few-shot
│   ├── conversao_formatos.py          # Step 3: LabelMe -> COCO / YOLO-seg / binary PNG masks
│   ├── mascara_vegetacao_exclusao.py  # Step 4: V-mask calibration (val_calibracao) & exclusion
│   ├── inferencia_sam31.py            # Step 5: Group A (SAM 3.1 & SAM 3 PCS)
│   ├── treino_baselines.py            # Step 6: Groups B & C training/inference
│   ├── avaliacao_metricas.py          # Step 7: Metrics, Group D & orthogonal error decomposition
│   ├── estatistica_e_figuras.py       # Step 8: Bootstrap/Wilcoxon/Holm & Figures 1-8 (300 DPI)
│   ├── verificar_integridade_repositorio.py  # Automated pre-commit & integrity audit
│   └── README.md                      # Module inventory & script roles
│
├── ImagensSumpatiens/                 # 153 raw RGB JPGs + 153 LabelMe JSONs (3,029 crop polygons)
│
├── Sumpatiens categorizada/           # Stratification manifests (CSV + JSON)
├── Sumpatiens_70_30/                  # Deterministic 70/30 split manifests (CSV + JSON)
├── Sumpatiens_FewShot/                # Single-plant few-shot seed manifests (CSV + JSON)
├── datasets_convertidos/              # Format conversion summary (resumo_conversao.json)
├── cache_predicoes/                   # Unified experiment index (indice_experimentos.csv, 321 rows)
│
└── outputs/
    ├── *.csv / *.json                 # 11 root evaluation & calibration files (incl. 38,400 decomp rows)
    ├── estatisticas/                  # 7 inferential statistics files (6,660 Wilcoxon+Holm rows)
    ├── figuras/
    │   ├── ptbr/                      # 8 publication figures in Portuguese (300 DPI PNG)
    │   └── en/                        # 8 publication figures in English (300 DPI PNG)
    └── auditoria_manual/              # Independent manual weed audit (n=40, 1,374 polygons)
        ├── manifesto_auditoria.csv
        ├── imagens_para_anotar/JSON/  # 40 LabelMe weed annotation JSONs
        ├── mascaras_manuais_real/     # 40 native-resolution binary weed masks (_weed_real.png)
        └── paineis_auditoria/         # 40 visual verification panels
```

### Dataverse Archival / Arquivamento no Dataverse

To keep the repository within GitHub size limits (`~836 MB`, largest file `11.87 MB`), heavy regenerable artifacts are **intentionally excluded** from Git and reserved for long-term archival in Dataverse (`<DEFINIR DATAVERSE DOI>`):

| Excluded Artifact / Artefato Excluído | Size / Tamanho | Reason / Motivo |
| :--- | :---: | :--- |
| `checkpoints/` (trained Group B/C weights) | `12.2 GB` | Exceeds GitHub limits; store on Dataverse |
| `cache_predicoes/grupo*/` & `mascara_vegetacao_sam31/` | `9.17 GB` | Regenerable by Steps 5–6; store on Dataverse |
| `datasets_convertidos/{coco,yolo_seg,masks_png}/` | `4.50 GB` | Deterministic output of Step 3 (`conversao_formatos.py`) |
| Duplicate JPGs in `Sumpatiens_70_30/`, `Sumpatiens_FewShot/`, `Sumpatiens categorizada/`, and `outputs/auditoria_manual/imagens_para_anotar/` | `~3.2 GB` | Byte-identical copies of `ImagensSumpatiens/` (rebuilt by Steps 1–2) |
| Root `*.pt` & `mobileclip_blt.ts` | `~740 MB` | Third-party pre-trained weights (downloadable automatically) |

---

## Quick Start / Início Rápido

### Track A: Fast Integrity Audit, Statistics & Figure Reproduction (CPU-Only, ~2 min)

```bash
# 1. Install dependencies / Instalar dependências
pip install -r fontes/requirements.txt

# 2. Verify repository integrity, counts, and safety checks / Verificar integridade
python fontes/verificar_integridade_repositorio.py

# 3. Reproduce inferential statistics & Figures 1-8 from outputs/ / Reproduzir estatísticas e figuras
python fontes/estatistica_e_figuras.py --metodo-v hsv --dpi 300 --n-boot 10000
```

### Track B: Full End-to-End GPU Reproduction (Steps 1–8)

1. Copy `.env.example` to `.env` and add your personal Hugging Face token authorized for `facebook/sam3` and `facebook/sam3.1` (**Meta SAM License**):
   ```bash
   cp .env.example .env
   ```
2. Follow the complete step-by-step protocol in **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)**.

---

## How to Cite / Como Citar

```bibtex
@article{sumpatiens_sam31_2026,
  author  = {Gianasi, João Paulo and Manhaussane, Dirson Rodrigues and Pinheiro, Vandeir Aniceto and Santos, Artur Vitório Andrade and Nunes, Eduardo Fernandes and Albiero, Daniel and Garcia, Angel Pontin},
  title   = {Few-Shot SAM 3.1 Segmentation with Semantic Exclusion for Weed Identification in SunPatiens (Impatiens x hybrida)},
  journal = {<DEFINIR PERIÓDICO>},
  year    = {2026},
  doi     = {<DEFINIR ARTIGO DOI>}
}

@software{sumpatiens_sam31_repo_2026,
  author  = {Gianasi, João Paulo and Manhaussane, Dirson Rodrigues and Pinheiro, Vandeir Aniceto and Santos, Artur Vitório Andrade and Nunes, Eduardo Fernandes and Albiero, Daniel and Garcia, Angel Pontin},
  title   = {Reproducibility Repository: Few-Shot SAM 3.1 Segmentation with Semantic Exclusion in SunPatiens},
  year    = {2026},
  url     = {https://github.com/EngenheiroAgricola/SunPatiens-dataset},
  doi     = {<DEFINIR DOI>}
}

@data{sumpatiens_sam31_dataverse_2026,
  author    = {Gianasi, João Paulo and Manhaussane, Dirson Rodrigues and Pinheiro, Vandeir Aniceto and Santos, Artur Vitório Andrade and Nunes, Eduardo Fernandes and Albiero, Daniel and Garcia, Angel Pontin},
  title     = {SunPatiens Weed Semantic Exclusion Dataset and Experimental Archives},
  publisher = {Dataverse},
  year      = {2026},
  doi       = {<DEFINIR DATAVERSE DOI>}
}
```

### Acknowledgments & Third-Party Materials / Agradecimentos e Materiais de Terceiros

Pre-trained weights for `facebook/sam3` and `facebook/sam3.1` were used in compliance with the official **Meta SAM License**. We acknowledge the work of Carion et al. (2026) (*SAM 3: Segment Anything with Concepts*). Code is released under the **MIT License**; original images, annotations, tables, and figures under **CC BY 4.0** (see [LICENSE](LICENSE)).
