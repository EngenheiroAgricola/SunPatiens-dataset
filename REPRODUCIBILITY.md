# Reproducibility Protocol / Protocolo de Reprodutibilidade

> **Authors / Autores:** `<PREENCHER AUTORES>`  
> **Repository DOI:** `<DEFINIR DOI>` | **Dataverse DOI:** `<DEFINIR DATAVERSE DOI>`  
> **Manuscript DOI:** `<DEFINIR ARTIGO DOI>`

---

## 1. Reference Computational Environment / Ambiente Computacional de Referência

| Component / Componente | Verified Version / Versão Verificada |
| :--- | :--- |
| **Operating System / SO** | Windows 11 (x64); scripts are cross-platform (`pathlib.Path`) |
| **Python** | `3.13.2` |
| **PyTorch** | `2.6.0+cu124` |
| **Ultralytics** | `8.4.9` |
| **SAM 3 / SAM 3.1 Backend** | Official `sam3` package (`facebook/sam3`, `facebook/sam3.1`) or `transformers` fallback |
| **GPU** | Single NVIDIA GeForce RTX 4050 Laptop (`6 GB` VRAM) |
| **Statistical libraries** | `numpy`, `scipy` (two-sided Wilcoxon signed-rank, Holm–Bonferroni), `matplotlib` (300 DPI) |

### Installation / Instalação

```bash
# [EN] Create an isolated virtual environment (recommended)
# [PT-BR] Criar ambiente virtual isolado (recomendado)
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# [EN] Install pinned-compatible dependencies from the repository root
# [PT-BR] Instalar dependências a partir da raiz do repositório
pip install -r fontes/requirements.txt

# [EN] Optional: Official native Meta SAM 3 / SAM 3.1 backend
# [PT-BR] Opcional: Backend nativo oficial da Meta para SAM 3 / SAM 3.1
pip install git+https://github.com/facebookresearch/sam3.git
```

---

## 2. Determinism and Leakage Controls / Determinismo e Controle de Vazamento

1. **Fixed global seeds / Sementes fixas:** `[42, 43, 44, 45, 46]` (primary seed: `42`).
2. **Strict image-level disjointness / Disjunção estrita de imagens:**
   - `treino_efetivo` (`92` images, `1,832` crop polygons) ∩ `val_calibracao` (`15` images, `5` per stratum) ∩ `teste_30` (`46` images, `854` crop polygons) = $\emptyset$.
   - *Transparency note / Nota de transparência:* `15` of the `53` collection dates are shared between `treino_70` and `teste_30`; this is explicitly reported as a limitation in Section 4.3 of the manuscript.
3. **Zero test leakage during calibration / Zero vazamento na calibração:**
   - HSV and ExG thresholds for the vegetation mask $V$ (`outputs/parametros_v_calibrados.json`) and early stopping criteria were tuned **exclusively** on `val_calibracao` (`n = 15`).
4. **Fair single-plant few-shot protocol / Protocolo justo de planta única:**
   - Same `K` values (`[1, 3, 5, 10, 20]`) and same `5` stratified draws across all families: `planta_unica` (15% isotropic margin) for visual-exemplar PCS/YOLOE models vs. `cena_isolada` (neighboring crop instances filled with local median substrate color) for supervised baselines.
5. **Identical morphological post-processing / Pós-processamento idêntico:**
   - Rectangular `3×3` opening + closing + removal of connected components `< 50 px` applied uniformly to all models at native image resolution.
6. **GPU latency protocol / Protocolo de latência em GPU:**
   - Controlled warm-up (`2` passes per Group B/C run and backend init in Group A), explicit `torch.cuda.synchronize()`, and peak VRAM recorded via `torch.cuda.max_memory_allocated()`.

---

## 3. Track A: Fast Reproduction of Statistics & Figures (CPU-Only)

**[EN]** All intermediate evaluation CSVs (`outputs/*.csv`) and manual audit masks (`outputs/auditoria_manual/mascaras_manuais_real/`) are included in this repository, allowing direct reproduction of all tables, statistical tests, and figures without a GPU or Hugging Face token.

**[PT-BR]** Todos os CSVs de avaliação (`outputs/*.csv`) e máscaras da auditoria manual (`outputs/auditoria_manual/mascaras_manuais_real/`) estão incluídos neste repositório, permitindo reproduzir tabelas, testes estatísticos e figuras sem GPU ou token do Hugging Face.

```bash
# Step A1: Verify file counts, schemas, polygon counts, exact decomposition identity & repo safety
python fontes/verificar_integridade_repositorio.py

# Step A2: Recompute 5-seed aggregations, bootstrap 95% CIs (B=10,000),
#          Wilcoxon + Holm-Bonferroni (6,660 tests), and Figures 1-8 (300 DPI, PT-BR & EN)
python fontes/estatistica_e_figuras.py --metodo-v hsv --dpi 300 --n-boot 10000
```

Expected key verification outputs / Saídas esperadas:
- `outputs/estatisticas/agregacao_sementes.csv`: `160` rows (`137` columns)
- `outputs/estatisticas/agregacao_grupo_d_estatisticas.csv`: `480` rows (`137` columns)
- `outputs/estatisticas/comparacoes_pareadas_wilcoxon.csv`: `6,660` rows (`18` columns)
- `outputs/estatisticas/agregacao_decomposicao_erro.csv`: `960` rows (`73` columns)
- `outputs/estatisticas/resumo_validacao_v_auditoria.csv`: `12` rows (`39` columns)
- `outputs/estatisticas/wilcoxon_auditoria_v.csv`: `21` rows (`14` columns)
- `outputs/figuras/{ptbr,en}/fig1_*.png` … `fig8_*.png` (`16` PNGs at `300 DPI`)

---

## 4. Track B: Full End-to-End GPU Reproduction (Steps 1–8)

### Prerequisites / Pré-requisitos

1. Request access to `facebook/sam3` and `facebook/sam3.1` on Hugging Face Hub under the **Meta SAM License**.
2. Create `.env` in the repository root from `.env.example` (never commit `.env`):
   ```env
   HF_TOKEN=<YOUR_HUGGINGFACE_TOKEN>
   HF_REPO_ID=facebook/sam3.1
   ```

### Exact Execution Commands / Comandos Exatos de Execução

Execute every command from the **repository root**:

```bash
# Step 1: Stratify 153 raw images by weed-cover density D_inv (baixa/media/alta)
python fontes/categorizar_densidade_verde.py

# Step 2: Create disjoint 70/30 split (92/15/46) and single-plant few-shot exemplars
python fontes/preparar_splits_e_fewshot.py

# Step 3: Convert LabelMe JSONs to COCO JSON, YOLO-seg TXT, and binary PNG masks
python fontes/conversao_formatos.py

# Step 4: Calibrate HSV and ExG vegetation masks V ONLY on val_calibracao (n=15)
python fontes/mascara_vegetacao_exclusao.py calibrar

# Step 5: Group A inference (SAM 3.1 & SAM 3 PCS + V_SAM3.1 mask) on single GPU
python fontes/inferencia_sam31.py --models all --regimes all --device cuda

# Step 6: Groups B & C training and inference (RTX 4050 6 GB settings used in manuscript)
python fontes/treino_baselines.py --models yoloe --regimes zero_shot_texto few_shot_exemplar --device cuda
python fontes/treino_baselines.py --models grounding_dino_sam --regimes zero_shot_texto --device cuda
python fontes/treino_baselines.py --models all --regimes full_supervision --epochs-override 30 --patience-override 8 --device cuda
python fontes/treino_baselines.py --models grupo_b hibrido_yolo_sam --regimes few_shot --epochs-override 25 --patience-override 8 --device cuda

# Step 7: Quantitative evaluation (HSV + ExG) + orthogonal error decomposition (n=40 manual audit)
python fontes/avaliacao_metricas.py --split teste_30 --metodos-v hsv exg
python fontes/avaliacao_metricas.py --somente-decomposicao --audit-masks-dir outputs/auditoria_manual/mascaras_manuais_real

# Step 8: Inferential statistics (B=10,000, Wilcoxon + Holm-Bonferroni) & Figures 1-8 (300 DPI)
python fontes/estatistica_e_figuras.py --metodo-v hsv --dpi 300 --n-boot 10000
```

> **Note on interactive LabelMe inspection of the manual audit / Nota sobre abertura no LabelMe:**
> To avoid duplicating `183 MB` of images on GitHub, the `40` raw audit `.jpg` files in `outputs/auditoria_manual/imagens_para_anotar/` were omitted because they are `40/40` SHA-256 identical to `ImagensSumpatiens/`. To inspect the weed polygons (`JSON/`) interactively in LabelMe, copy those `40` matching `.jpg` files back from `ImagensSumpatiens/`:
> ```powershell
> # PowerShell (from repository root):
> Import-Csv outputs\auditoria_manual\manifesto_auditoria.csv | ForEach-Object {
>   Copy-Item "ImagensSumpatiens\$($_.image_id).jpg" "outputs\auditoria_manual\imagens_para_anotar\" -Force
> }
> ```

---

## 5. Dataverse Deposit Checklist / Checklist de Depósito no Dataverse

When depositing the complementary archive at `<DEFINIR DATAVERSE DOI>`, upload:
1. `checkpoints/` (`12.2 GB`: trained weights for all Group B/C seeds).
2. `cache_predicoes/` (`9.17 GB`: full prediction masks, RLE instance JSONs, and `mascara_vegetacao_sam31/`).
3. `SHA-256` checksum manifest for all uploaded tar/zip archives.
4. Update `<DEFINIR DOI>`, `<DEFINIR DATAVERSE DOI>`, `<DEFINIR ARTIGO DOI>`, and `<PREENCHER AUTORES>` in `README.md`, `CITATION.cff`, `LICENSE`, `REPRODUCIBILITY.md`, `DATA_DICTIONARY.md`, `fontes/*.py`, and the manuscript LaTeX file.
