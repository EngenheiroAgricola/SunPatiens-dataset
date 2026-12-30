# `fontes/`: Pipeline Source Code / Código-Fonte do Pipeline

> **Authors / Autores:** `<PREENCHER AUTORES>`  
> **Repository DOI:** `<DEFINIR DOI>` | **Dataverse DOI:** `<DEFINIR DATAVERSE DOI>`  
> **License / Licença:** MIT License (code / código)

---

## [EN] Overview | [PT-BR] Visão Geral

**[EN]** This directory contains all reproducible Python scripts, configuration files, and dependency declarations for the experimental pipeline evaluating single-class crop segmentation (`sunpatiens`) and semantic exclusion ($M_{\text{weed}} = V \setminus M_{\text{crop}}$) in *SunPatiens* (*Impatiens* $\times$ *hybrida*). All paths resolve strictly relative to the repository root (`PROJECT_ROOT = Path(__file__).resolve().parent.parent`). Every Python module includes bilingual `[EN]` / `[PT-BR]` docstrings and inline comments.

**[PT-BR]** Este diretório reúne todos os scripts Python reprodutíveis, arquivos de configuração e dependências do pipeline experimental que avalia a segmentação de classe única da cultura (`sunpatiens`) e a exclusão semântica ($M_{\text{invasora}} = V \setminus M_{\text{cultura}}$) em *SunPatiens* (*Impatiens* $\times$ *hybrida*). Todos os caminhos são resolvidos exclusivamente de forma relativa à raiz do repositório (`PROJECT_ROOT = Path(__file__).resolve().parent.parent`). Todos os módulos Python possuem *docstrings* e comentários bilíngues `[EN]` / `[PT-BR]`.

---

## Script Inventory / Inventário de Scripts

| File / Arquivo | Role / Papel no Pipeline | Key Outputs / Saídas Principais |
| :--- | :--- | :--- |
| `config_experimento.yaml` | Central configuration (seeds, $K$, prompts, $V$ grid, morphology, models, stats) / Configuração central. | Unified parameters / Parâmetros unificados |
| `requirements.txt` | Python dependencies (verified on Python 3.13.2, PyTorch 2.6.0+cu124) / Dependências Python. | Reproducible environment / Ambiente reproduzível |
| `categorizar_densidade_verde.py` | Stratifies 153 image+JSON pairs by weed density $D_{\text{inv}}$ (`baixa`, `media`, `alta`) / Estratificação por $D_{\text{inv}}$. | `Sumpatiens categorizada/` |
| `preparar_splits_e_fewshot.py` | Creates disjoint 70/30 split (`92/15/46`) and single-plant few-shot exemplars ($K \in \{1,3,5,10,20\}$, 5 seeds) / Split e exemplares *few-shot*. | `Sumpatiens_70_30/`, `Sumpatiens_FewShot/` |
| `conversao_formatos.py` | Converts LabelMe polygons to COCO JSON, YOLO-seg, and binary PNG masks / Conversão de formatos. | `datasets_convertidos/` |
| `mascara_vegetacao_exclusao.py` | Calibrates $V$ (HSV, ExG) exclusively on `val_calibracao` ($n=15$) and applies semantic exclusion / Calibração de $V$ e exclusão. | `outputs/parametros_v_calibrados.json` |
| `inferencia_sam31.py` | **Group A** inference (`facebook/sam3.1`, `facebook/sam3`): ZS ($T$), FS ($I$), multimodal ($T+I$), and $V_{\text{SAM3.1}}$. | `cache_predicoes/`, `outputs/latencia_vram_sam31.csv` |
| `treino_baselines.py` | **Groups B & C** training/inference (YOLOv8/11-seg, Mask R-CNN, U-Net, Grounded-SAM, YOLOE, Hybrid). | `checkpoints/`, `outputs/treino_baselines_metricas.csv` |
| `avaliacao_metricas.py` | Computes crop/weed metrics, Group D strata, IoU/trade-off curves, manual audit ($n=40$), and orthogonal error decomposition ($\varepsilon_{\text{total}} = \varepsilon_{\text{cultura}} + \varepsilon_V - \varepsilon_{\text{inter}}$). | `outputs/*.csv`, `outputs/auditoria_manual/` |
| `estatistica_e_figuras.py` | Aggregates 5 seeds, stratified bootstrap 95% CI ($B=10{,}000$), Wilcoxon + Holm-Bonferroni, $d_z$, $r_{\text{rb}}$, and Figures 1–8 (300 DPI, PT-BR & EN). | `outputs/estatisticas/*.csv`, `outputs/figuras/{ptbr,en}/*.png` |
| `verificar_integridade_repositorio.py` | Audits dataset counts, JSON integrity, exact error-decomposition identity, figure presence, and absence of secrets/absolute paths / Auditoria de integridade para GitHub. | Console PASS/FAIL report (optional JSON) |

---

## Quick Verification / Verificação Rápida

```bash
# [EN] Run from the repository root / [PT-BR] Executar na raiz do repositório:
python fontes/verificar_integridade_repositorio.py
```

For full Track A (CPU-only) and Track B (end-to-end GPU) reproduction commands, see [../REPRODUCIBILITY.md](../REPRODUCIBILITY.md).
