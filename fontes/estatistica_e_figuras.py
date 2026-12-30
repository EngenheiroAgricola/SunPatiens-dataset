#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[EN] Statistical Analysis and Publication Figure Generation (300 DPI).

Consumes the quantitative CSV reports produced by ``fontes/avaliacao_metricas.py``
and executes the full inferential statistics and visualization pipeline:

Manuscript Section & Equation Mapping:
1. Cross-seed aggregation across the 5 deterministic seeds (``[42, 43, 44, 45, 46]``):
   - Mean ± SD across seeds for each experimental configuration;
   - Median, IQR, and 95% confidence interval (IC 95%) via stratified percentile
     bootstrap (``B = 10,000`` resamples, ``alpha = 0.05``) stratified across the
     Group D weed-infestation tiers (``baixa``, ``media``, ``alta``) over ``teste_30``.
2. Paired non-parametric hypothesis testing over identical test images (n = 46):
   - Two-sided Wilcoxon signed-rank test (``zero_method="wilcox"``);
   - Sequential Holm-Bonferroni adjustment to control the family-wise error rate
     (FWER <= ``alpha = 0.05``) within each metric comparison family.
3. Paired effect sizes:
   - Paired Cohen's ``d_z = mean(diff) / sd(diff)`` (ddof = 1);
   - Rank-biserial correlation ``r_rb = (W+ - W-) / (W+ + W-)`` with qualitative
     magnitude thresholds (trivial < 0.10, small < 0.30, moderate < 0.50, large >= 0.50).
4. Manual audit aggregation (n = 40 stratified subset):
   - Oracle vegetation mask ``V`` validation (HSV, ExG, SAM 3.1 text) vs. ``G_real``;
   - Paired Wilcoxon + Holm-Bonferroni across ``V`` methods;
   - Orthogonal error decomposition aggregation (``eps_total = eps_crop + eps_V - eps_inter``).
5. High-resolution (300 DPI) colorblind-safe (Okabe-Ito palette) bilingual figures
   (``ptbr/`` and ``en/``, no embedded figure titles per journal standards):
   - Figure 1: Few-shot learning curves (Performance vs. K) with 95% bootstrap CI bands;
   - Figure 2: Instance F1 sensitivity curve across IoU thresholds [0.50..0.95 step 0.05];
   - Figure 3: Crop Recall vs. Surrogate Weed Precision trade-off sweep;
   - Figure 4: Accuracy vs. Latency Pareto frontier (log-scaled when needed);
   - Figure 5: Group D infestation-tier stratification (Crop Recall & leakage L_{c->w});
   - Figure 6: Qualitative semantic exclusion overlays (SAM 3.1 K=3 + HSV);
   - Figure 7: Single-plant few-shot exemplar protocol (isolated scene vs. masked crop);
   - Figure 8: Formal orthogonal error decomposition & oracle V validation (n = 40).

Inputs:
- ``outputs/metricas_por_experimento.csv`` & ``outputs/metricas_por_imagem.csv``
- Optional ``metricas_grupo_d_por_categoria.csv``, ``curva_f1_iou.csv``,
  ``curva_tradeoff_confianca.csv``, ``decomposicao_erro.csv``,
  ``validacao_v_auditoria_manual.csv``

Outputs:
- ``outputs/estatisticas/*.csv`` & ``resumo_estatistico.json``
- ``outputs/figuras/{ptbr,en}/fig{1..8}_*.png`` (plus root PT-BR mirror)

CLI Examples:
    python fontes/estatistica_e_figuras.py --metodo-v hsv --dpi 300
    python fontes/estatistica_e_figuras.py --n-boot 10000 --alpha 0.05 --compare-all-pairs

-------------------------------------------------------------------------------
[PT-BR] Análise Estatística Inferencial e Geração de Figuras de Publicação (300 DPI).

Consome os relatórios CSV produzidos por ``fontes/avaliacao_metricas.py`` e executa:
1. Agregação estatística entre as 5 sementes (``seeds = [42, 43, 44, 45, 46]``):
   Média ± DP entre sementes, Mediana e IQR sobre ``teste_30``, e Intervalo de
   Confiança de 95% (IC 95%) por bootstrap estratificado com B = 10.000 reamostragens.
2. Comparações pareadas sobre as mesmas imagens de teste (n = 46) via teste dos
   postos sinalizados de Wilcoxon bicaudal, com ajuste sequencial de Holm-Bonferroni
   para controle da taxa de erro familiar (FWER, alpha = 0.05).
3. Tamanhos de efeito pareados:
   - d de Cohen pareado (``d_z = media(diff) / dp(diff)``)
   - Correlação rank-biserial (``r_rb = (W+ - W-) / (W+ + W-)``)
4. Agregação da auditoria manual independente (n = 40) e validação oráculo de ``V``.
5. Geração das Figuras 1–8 em alta resolução (300 DPI, paleta Okabe-Ito segura
   para daltonismo, versões PT-BR e EN sem títulos internos).

Todos os caminhos são estritamente relativos à raiz do projeto.

Exemplos de CLI:
    python fontes/estatistica_e_figuras.py --metodo-v hsv --dpi 300
    python fontes/estatistica_e_figuras.py --n-boot 10000 --alpha 0.05 --compare-all-pairs

Metadata / Metadados:
- Authors / Autores: <PREENCHER AUTORES>
- Repository DOI: <DEFINIR DOI>
- Dataverse DOI: <DEFINIR DATAVERSE DOI>
- License / Licença: MIT (Code)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy import stats


# =============================================================================
# [EN] Project Paths, Okabe-Ito Palette & Key Metrics | [PT-BR] Caminhos, Paleta e Métricas
# =============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent  # [EN] Repository root | [PT-BR] Raiz do repositório
FONTES_DIR: Path = Path(__file__).resolve().parent           # [EN] Source scripts dir | [PT-BR] Diretório de scripts
if str(FONTES_DIR) not in sys.path:
    sys.path.insert(0, str(FONTES_DIR))

import mascara_vegetacao_exclusao as mve


DEFAULT_CONFIG_PATH: Path = FONTES_DIR / "config_experimento.yaml"
CATEGORIES: Tuple[str, ...] = ("baixa", "media", "alta")  # [EN] Group D strata | [PT-BR] Estratos do Grupo D

# [EN] Okabe-Ito colorblind-safe qualitative palette (Q1 publication standard)
# [PT-BR] Paleta Okabe-Ito segura para daltonismo (padrão Q1)
Q1_PALETTE: Tuple[str, ...] = (
    "#0072B2",  # [EN] blue | [PT-BR] azul
    "#D55E00",  # [EN] vermilion | [PT-BR] vermelhão
    "#009E73",  # [EN] bluish green | [PT-BR] verde azulado
    "#CC79A7",  # [EN] reddish purple | [PT-BR] magenta
    "#E69F00",  # [EN] orange | [PT-BR] laranja
    "#56B4E9",  # [EN] sky blue | [PT-BR] azul claro
    "#F0E442",  # [EN] yellow | [PT-BR] amarelo
    "#332288",  # [EN] indigo | [PT-BR] índigo
    "#882255",  # [EN] wine | [PT-BR] vinho
    "#44AA99",  # [EN] teal | [PT-BR] turquesa
)

# [EN] Primary crop and semantic weed-exclusion metrics aggregated across seeds
# [PT-BR] Métricas principais da cultura e exclusão semântica agregadas entre sementes
KEY_METRICS: Tuple[str, ...] = (
    "recall_pixel_cultura",
    "recall_inst_50",
    "precisao_pixel_cultura",
    "precisao_inst_50",
    "f1_inst_50",
    "dice_cultura",
    "iou_cultura",
    "miou_binario",
    "ap50",
    "ap50_95",
    "boundary_f1",
    "mae_contagem",
    "vazamento_cultura_invasora",
    "iou_invasora_substituto",
    "dice_invasora_substituto",
    "precisao_invasora_substituta",
    "erro_abs_area_invasora_pct",
)


# =============================================================================
# [EN] Path, Matplotlib Style & CSV Helpers | [PT-BR] Utilitários de Caminho, Estilo e CSV
# =============================================================================
def format_portable_path(path: Path, base_dir: Path = PROJECT_ROOT) -> str:
    """
    [EN] Return a portable POSIX path relative to the repository root.

    Args:
        path: Filesystem path to format.
        base_dir: Reference base directory (defaults to ``PROJECT_ROOT``).

    Returns:
        Relative POSIX path string (or basename on cross-drive fallback).

    [PT-BR] Retorna caminho POSIX relativo à raiz do projeto para portabilidade
    entre sistemas operacionais.

    Parâmetros:
        path: Caminho a ser formatado.
        base_dir: Diretório base de referência (padrão: ``PROJECT_ROOT``).

    Retorno:
        String POSIX relativa ou apenas nome do arquivo em fallback.
    """
    resolved = path.resolve()
    try:
        return resolved.relative_to(base_dir).as_posix()
    except ValueError:
        try:
            return Path(os.path.relpath(resolved, base_dir)).as_posix()
        except ValueError:
            return resolved.name


def resolve_project_path(rel_or_path: str | Path) -> Path:
    """
    [EN] Resolve a relative path against ``PROJECT_ROOT``; leave absolute paths unchanged.

    Args:
        rel_or_path: Relative or absolute path.

    Returns:
        Resolved ``Path`` object.

    [PT-BR] Resolve caminho relativo a partir de ``PROJECT_ROOT``.

    Parâmetros:
        rel_or_path: Caminho relativo ou absoluto.

    Retorno:
        Objeto ``Path`` resolvido.
    """
    p = Path(rel_or_path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def configure_q1_matplotlib_style() -> None:
    """
    [EN] Apply clean Q1 scientific-journal typography and styling to Matplotlib rcParams.
    Removes top/right spines, enforces white backgrounds, and uses compact sans-serif fonts.

    [PT-BR] Aplica estilo tipográfico limpo de periódico científico Q1 ao Matplotlib,
    removendo bordas superior/direita e padronizando fontes e legendas.
    """
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )


def read_csv_dicts(csv_path: Path) -> List[dict]:
    """
    [EN] Read a UTF-8 BOM CSV file into a list of dicts; return ``[]`` if missing.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        List of row dictionaries, or empty list when file does not exist.

    [PT-BR] Lê CSV UTF-8 BOM para lista de dicionários; retorna vazio se não existir.

    Parâmetros:
        csv_path: Caminho do arquivo CSV.

    Retorno:
        Lista de dicionários por linha ou lista vazia se ausente.
    """
    if not csv_path.is_file():
        return []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_dicts(rows: Sequence[dict], output_path: Path) -> None:
    """
    [EN] Write a sequence of row dicts to a UTF-8 BOM CSV file (creates parent dirs).

    Args:
        rows: Non-empty sequence of dictionaries sharing keys.
        output_path: Destination CSV path.

    [PT-BR] Escreve lista de dicionários em CSV UTF-8 BOM criando diretórios pai.

    Parâmetros:
        rows: Sequência de dicionários com chaves idênticas.
        output_path: Caminho de saída do CSV.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _to_float(val: Any) -> Optional[float]:
    """
    [EN] Safely convert a CSV string value to ``float``, returning ``None`` for empty/NaN.

    Args:
        val: Raw cell value.

    Returns:
        Finite float or ``None``.

    [PT-BR] Converte valor textual para float ignorando strings vazias e NaN.

    Parâmetros:
        val: Valor bruto da célula CSV.

    Retorno:
        Float finito ou ``None``.
    """
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() == "nan":
        return None
    try:
        v = float(s)
        return None if math.isnan(v) else v
    except ValueError:
        return None


def _to_k_str(val: Any) -> str:
    """
    [EN] Normalize the few-shot exemplar count ``K`` to a canonical integer string.

    Args:
        val: Raw value from CSV (e.g., ``3``, ``3.0``, ``"None"``, ``""``).

    Returns:
        Canonical string (e.g., ``"3"`` or ``""``).

    [PT-BR] Normaliza o campo ``K`` para agrupamento consistente entre CSVs.

    Parâmetros:
        val: Valor bruto de ``K``.

    Retorno:
        String canônica inteira ou string vazia.
    """
    if val is None:
        return ""
    s = str(val).strip()
    if s == "" or s.lower() == "none":
        return ""
    try:
        return str(int(float(s)))
    except ValueError:
        return s


def config_display_label(row: dict) -> str:
    """
    [EN] Build a compact human-readable label summarizing one experimental configuration.

    Args:
        row: Experiment metadata dictionary.

    Returns:
        Formatted display label (model, regime, optional ``K``, optional prompt preview).

    [PT-BR] Gera rótulo legível e compacto de uma configuração experimental.

    Parâmetros:
        row: Dicionário com metadados do experimento.

    Retorno:
        String de exibição compacta.
    """
    modelo = str(row.get("variante") or row.get("modelo") or "").strip()
    if "/" in modelo:
        modelo = modelo.split("/")[-1]
    regime = str(row.get("regime", "")).strip()
    k_str = _to_k_str(row.get("k"))
    prompt = str(row.get("prompt", "")).strip()

    regime_short = {
        "zero_shot_texto": "Zero-Shot (T)",
        "few_shot_exemplar": "Few-Shot (I)",
        "texto_mais_exemplar": "Few-Shot (T+I)",
        "few_shot": "Few-Shot",
        "full_supervision": "Full (n=92)",
    }.get(regime, regime)

    parts = [modelo, regime_short]
    if k_str:
        parts.append(f"K={k_str}")
    if regime == "zero_shot_texto" and prompt:
        parts.append(f"[{prompt[:18]}]")
    return " | ".join(p for p in parts if p)


def config_group_key(row: dict, include_k: bool = True, include_v: bool = True) -> Tuple[str, ...]:
    """
    [EN] Build the canonical hashable key grouping all 5 seeds of one configuration.

    Args:
        row: Metric row dictionary.
        include_k: Include few-shot shot count ``K`` in key.
        include_v: Include vegetation-mask method ``metodo_v`` in key.

    Returns:
        Tuple of normalized string identifiers.

    [PT-BR] Chave canônica agrupando as 5 sementes de uma mesma configuração.

    Parâmetros:
        row: Dicionário de linha de métrica.
        include_k: Se inclui ``K`` na chave.
        include_v: Se inclui ``metodo_v`` na chave.

    Retorno:
        Tupla de strings identificadoras normalizadas.
    """
    base = [
        str(row.get("grupo", "")).strip(),
        str(row.get("modelo", "")).strip(),
        str(row.get("variante", "")).strip(),
        str(row.get("regime", "")).strip(),
    ]
    if include_k:
        base.append(_to_k_str(row.get("k")))
    base.append(str(row.get("prompt", "")).strip())
    if include_v:
        base.append(str(row.get("metodo_v", "")).strip())
    return tuple(base)


# =============================================================================
# [EN] Inferential Statistics & Effect Sizes | [PT-BR] Estatística Inferencial e Efeitos
# =============================================================================
def stratified_bootstrap_ci(
    values: Sequence[float],
    strata: Optional[Sequence[str]] = None,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    [EN] Estimate a ``(1 - alpha)`` percentile confidence interval via stratified bootstrap.
    Uses chunked vectorized resampling (``chunk = 1000``) to keep peak RAM low for
    ``B = 10,000`` replicates while preserving exact stratum sample sizes across
    Group D infestation tiers (``baixa``, ``media``, ``alta``).

    Args:
        values: Observed per-image metric values.
        strata: Optional stratum labels matching ``values``.
        n_boot: Number of bootstrap replicates (default: ``10000``).
        alpha: Significance level (default: ``0.05`` for 95% CI).
        seed: Deterministic RNG seed for full reproducibility.

    Returns:
        Tuple ``(ci_low, ci_high)``.

    [PT-BR] Estima Intervalo de Confiança ``(1 - alpha)`` por bootstrap percentílico
    estratificado com ``B = n_boot`` reamostragens (padrão: 10.000), preservando a
    proporção dos estratos do Grupo D (``baixa``, ``media``, ``alta``).

    Parâmetros:
        values: Valores observados por imagem.
        strata: Rótulos opcionais de estrato alinhados a ``values``.
        n_boot: Número de reamostragens bootstrap (padrão: 10.000).
        alpha: Nível de significância (padrão: 0.05 -> IC 95%).
        seed: Semente determinística para reprodutibilidade.

    Retorno:
        Tupla ``(ic_inferior, ic_superior)``.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1 or float(np.std(arr)) == 0.0:
        v = float(arr[0])
        return v, v

    rng = np.random.default_rng(seed)
    n_total = arr.size

    if strata is None or len(set(strata)) <= 1:
        boot_means = np.empty(n_boot, dtype=np.float64)
        chunk = 1000
        for start in range(0, n_boot, chunk):
            b_cur = min(chunk, n_boot - start)
            idx = rng.integers(0, n_total, size=(b_cur, n_total))
            boot_means[start : start + b_cur] = np.mean(arr[idx], axis=1)
    else:
        strata_arr = np.asarray(list(strata))
        groups = [arr[strata_arr == s] for s in sorted(set(strata)) if np.any(strata_arr == s)]
        boot_sums = np.zeros(n_boot, dtype=np.float64)
        chunk = 1000
        for g_vals in groups:
            ng = g_vals.size
            for start in range(0, n_boot, chunk):
                b_cur = min(chunk, n_boot - start)
                idx = rng.integers(0, ng, size=(b_cur, ng))
                boot_sums[start : start + b_cur] += np.sum(g_vals[idx], axis=1)
        boot_means = boot_sums / float(n_total)

    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(boot_means, [q_low, q_high])
    return float(ci_low), float(ci_high)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """
    [EN] Apply sequential Holm-Bonferroni step-down correction for multiple comparisons.
    Controls the family-wise error rate (FWER) while preserving the input ordering.

    Args:
        p_values: Sequence of raw two-sided p-values for one comparison family.

    Returns:
        Adjusted p-values clamped to ``[0, 1]`` in the original input order.

    [PT-BR] Aplica correção sequencial de Holm-Bonferroni para múltiplas comparações,
    controlando a FWER e mantendo a ordem original da entrada.

    Parâmetros:
        p_values: Sequência de valores-p brutos da família de comparações.

    Retorno:
        Lista de valores-p ajustados em ``[0, 1]`` na ordem original.
    """
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank_idx
        p_adj = min(1.0, float(p_val) * float(factor))
        running_max = max(running_max, p_adj)
        adjusted[orig_idx] = running_max
    return adjusted


def compute_paired_wilcoxon_and_effects(
    x_vals: Sequence[float],
    y_vals: Sequence[float],
) -> Dict[str, float | str]:
    """
    [EN] Compute two-sided paired Wilcoxon signed-rank test and paired effect sizes.
    Reports:
      - Paired Cohen's ``d_z = mean(x - y) / sd(x - y)`` (ddof = 1, guarded if ``sd <= 1e-12``);
      - Rank-biserial correlation ``r_rb = (W+ - W-) / (W+ + W-)`` with qualitative tier.
    Guards against all-zero differences (``n_nz == 0``) and SciPy ``ValueError`` edges.

    Args:
        x_vals: Paired measurements for model/method A.
        y_vals: Paired measurements for model/method B (same length & order).

    Returns:
        Dictionary of paired summary statistics, Wilcoxon ``W``, raw ``p``, ``d_z``, and ``r_rb``.

    [PT-BR] Calcula teste pareado bicaudal de Wilcoxon, ``d`` de Cohen pareado (``d_z``)
    e correlação rank-biserial (``r_rb``), com proteções numéricas para diferenças
    nulas ou desvios-padrão degenerados.

    Parâmetros:
        x_vals: Medições pareadas do modelo/método A.
        y_vals: Medições pareadas do modelo/método B.

    Retorno:
        Dicionário com estatísticas pareadas, ``W``, ``p_bruto``, ``d_z``, ``r_rb`` e magnitude.
    """
    x = np.asarray(x_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    if x.shape != y.shape or x.size == 0:
        raise ValueError("Vetores pareados inválidos ou de tamanhos distintos.")

    diff = x - y
    n = int(diff.size)
    mean_diff = float(np.mean(diff))
    median_diff = float(np.median(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    cohen_dz = (mean_diff / std_diff) if std_diff > 1e-12 else 0.0

    # [EN] Guard: exclude exact ties (|diff| <= 1e-12) for Wilcoxon ranks and rank-biserial r_rb
    # [PT-BR] Proteção: exclui empates exatos (|diff| <= 1e-12) para Wilcoxon e correlação rank-biserial
    nz_mask = np.abs(diff) > 1e-12
    d_nz = diff[nz_mask]
    n_nz = int(d_nz.size)
    if n_nz == 0:
        w_stat = 0.0
        p_val = 1.0
        r_rb = 0.0
    else:
        ranks = stats.rankdata(np.abs(d_nz), method="average")
        w_pos = float(np.sum(ranks[d_nz > 0.0]))
        w_neg = float(np.sum(ranks[d_nz < 0.0]))
        total_rank_sum = w_pos + w_neg
        r_rb = ((w_pos - w_neg) / total_rank_sum) if total_rank_sum > 0 else 0.0
        w_stat = min(w_pos, w_neg)
        try:
            res_w = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
            p_val = float(res_w.pvalue)
            if math.isnan(p_val):
                p_val = 1.0
        except ValueError:
            p_val = 1.0

    abs_r = abs(r_rb)
    if abs_r < 0.10:
        mag_rb = "trivial"
    elif abs_r < 0.30:
        mag_rb = "pequeno"
    elif abs_r < 0.50:
        mag_rb = "moderado"
    else:
        mag_rb = "grande"

    return {
        "n_pares": float(n),
        "n_nao_nulos": float(n_nz),
        "media_a": float(np.mean(x)),
        "media_b": float(np.mean(y)),
        "diferenca_media": mean_diff,
        "diferenca_mediana": median_diff,
        "wilcoxon_stat": float(w_stat),
        "p_bruto": float(p_val),
        "cohen_d_pareado": float(cohen_dz),
        "rank_biserial_r": float(r_rb),
        "magnitude_r": mag_rb,
    }


def aggregate_across_seeds(
    per_exp_rows: Sequence[dict],
    per_img_rows: Sequence[dict],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> List[dict]:
    """
    [EN] Aggregate performance across the 5 random seeds and compute stratified bootstrap CIs.
    Reports Mean ± SD across seeds alongside Median, IQR, and 95% bootstrap CI
    computed on per-image seed-averaged scores over ``teste_30``.

    Args:
        per_exp_rows: Rows from ``metricas_por_experimento.csv`` (or one Group D stratum).
        per_img_rows: Rows from ``metricas_por_imagem.csv`` matching the same scope.
        n_boot: Bootstrap iterations (default: ``10000``).
        alpha: Significance level (default: ``0.05``).
        seed: Bootstrap RNG seed.

    Returns:
        List of aggregated configuration dictionaries.

    [PT-BR] Agrega Média ± DP entre as 5 sementes e calcula Mediana, IQR e IC 95%
    por bootstrap estratificado sobre as imagens de ``teste_30``.

    Parâmetros:
        per_exp_rows: Linhas de ``metricas_por_experimento.csv`` (ou um estrato Grupo D).
        per_img_rows: Linhas de ``metricas_por_imagem.csv`` no mesmo escopo.
        n_boot: Número de reamostragens bootstrap (padrão: 10.000).
        alpha: Nível de significância (padrão: 0.05).
        seed: Semente determinística do bootstrap.

    Retorno:
        Lista de dicionários agregados por configuração experimental.
    """
    exp_groups: Dict[Tuple[str, ...], List[dict]] = defaultdict(list)
    for row in per_exp_rows:
        exp_groups[config_group_key(row)].append(row)

    # Índice de métricas por imagem -> média por imagem entre as sementes do mesmo grupo
    img_groups: Dict[Tuple[str, ...], Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in per_img_rows:
        gk = config_group_key(row)
        img_id = str(row.get("image_id", "")).strip()
        if img_id:
            img_groups[gk][img_id].append(row)

    aggregated_rows: List[dict] = []
    for gk in sorted(exp_groups.keys()):
        rows = exp_groups[gk]
        rep = rows[0]
        seeds_found = sorted({str(r.get("seed", "")).strip() for r in rows if str(r.get("seed", "")).strip()})

        out: Dict[str, Any] = {
            "grupo": rep.get("grupo", ""),
            "modelo": rep.get("modelo", ""),
            "variante": rep.get("variante", ""),
            "regime": rep.get("regime", ""),
            "k": _to_k_str(rep.get("k")),
            "prompt": rep.get("prompt", ""),
            "metodo_v": rep.get("metodo_v", ""),
            "categoria": rep.get("categoria", "global"),
            "rotulo": config_display_label(rep),
            "n_sementes": len(rows),
            "sementes": ",".join(seeds_found),
            "n_imagens": rep.get("n_imagens", ""),
        }

        # Latência, VRAM e tempo de treino (Média ± DP entre execuções/sementes)
        for bench_col in ("latencia_media_ms", "vram_pico_mb", "tempo_treino_s"):
            b_vals = [v for r in rows if (v := _to_float(r.get(bench_col))) is not None]
            if b_vals:
                arr_b = np.asarray(b_vals, dtype=np.float64)
                dp_b = float(np.std(arr_b, ddof=1)) if arr_b.size > 1 else 0.0
                out[f"{bench_col}_media"] = round(float(np.mean(arr_b)), 4)
                out[f"{bench_col}_dp"] = round(dp_b, 4)
            else:
                out[f"{bench_col}_media"] = ""
                out[f"{bench_col}_dp"] = ""

        # Métricas principais: Média ± DP entre sementes + Mediana/IQR/IC95% sobre imagens
        img_map = img_groups.get(gk, {})
        for mk in KEY_METRICS:
            # 1) Agregação entre sementes (a partir do resumo por experimento)
            seed_vals = [v for r in rows if (v := _to_float(r.get(mk))) is not None]
            if not seed_vals and mk in ("ap50", "ap50_95"):
                img_key = f"{mk}_img"
                seed_vals = []
                for r_exp in rows:
                    s_val = str(r_exp.get("seed", "")).strip()
                    vals_s = [
                        v
                        for lst in img_map.values()
                        for ir in lst
                        if str(ir.get("seed", "")).strip() == s_val
                        and (v := _to_float(ir.get(img_key))) is not None
                    ]
                    if vals_s:
                        seed_vals.append(float(np.mean(vals_s)))

            if seed_vals:
                s_arr = np.asarray(seed_vals, dtype=np.float64)
                s_mean = float(np.mean(s_arr))
                s_std = float(np.std(s_arr, ddof=1)) if s_arr.size > 1 else 0.0
                out[f"{mk}_media"] = round(s_mean, 6)
                out[f"{mk}_dp"] = round(s_std, 6)
                out[f"{mk}_media_dp"] = f"{s_mean:.4f} ± {s_std:.4f}"
            else:
                out[f"{mk}_media"] = ""
                out[f"{mk}_dp"] = ""
                out[f"{mk}_media_dp"] = ""

            # 2) Bootstrap IC 95%, Mediana e IQR sobre imagens (média por imagem entre sementes)
            img_lookup_key = (
                "erro_abs_contagem"
                if mk == "mae_contagem"
                else (f"{mk}_img" if mk in ("ap50", "ap50_95") else mk)
            )
            per_img_means: List[float] = []
            per_img_cats: List[str] = []
            for img_id in sorted(img_map.keys()):
                vals_i = [
                    v
                    for ir in img_map[img_id]
                    if (v := _to_float(ir.get(img_lookup_key))) is not None
                ]
                if vals_i:
                    per_img_means.append(float(np.mean(vals_i)))
                    per_img_cats.append(str(img_map[img_id][0].get("categoria", "")))

            if per_img_means:
                i_arr = np.asarray(per_img_means, dtype=np.float64)
                q25, med, q75 = np.percentile(i_arr, [25.0, 50.0, 75.0])
                ci_lo, ci_hi = stratified_bootstrap_ci(
                    i_arr, strata=per_img_cats, n_boot=n_boot, alpha=alpha, seed=seed
                )
                out[f"{mk}_mediana"] = round(float(med), 6)
                out[f"{mk}_iqr"] = round(float(q75 - q25), 6)
                out[f"{mk}_ic95_inf"] = round(ci_lo, 6)
                out[f"{mk}_ic95_sup"] = round(ci_hi, 6)
            else:
                out[f"{mk}_mediana"] = ""
                out[f"{mk}_iqr"] = ""
                out[f"{mk}_ic95_inf"] = ""
                out[f"{mk}_ic95_sup"] = ""

        aggregated_rows.append(out)
    return aggregated_rows


def run_pairwise_statistical_tests(
    per_img_rows: Sequence[dict],
    alpha: float = 0.05,
    metrics_to_test: Sequence[str] = (
        "recall_pixel_cultura",
        "recall_inst_50",
        "dice_cultura",
        "iou_cultura",
        "boundary_f1",
        "erro_abs_contagem",
        "vazamento_cultura_invasora",
        "iou_invasora_substituto",
        "erro_abs_area_invasora_pct",
    ),
    compare_all_pairs: bool = False,
) -> List[dict]:
    """
    [EN] Run paired Wilcoxon signed-rank comparisons across models on identical test images.
    Averages each image's scores across seeds within each configuration before pairing,
    applies Holm-Bonferroni correction per ``(metodo_v, metric)`` family, and reports
    paired Cohen's ``d_z`` and rank-biserial ``r_rb``.

    Args:
        per_img_rows: Rows from ``metricas_por_imagem.csv``.
        alpha: Family-wise significance level (default: ``0.05``).
        metrics_to_test: Tuple of metric column names to test.
        compare_all_pairs: If ``True``, test all unique configuration pairs instead
            of focal SAM 3.1 comparisons only.

    Returns:
        List of pairwise statistical test result dictionaries.

    [PT-BR] Executa comparações pareadas sobre as mesmas imagens (média por imagem
    entre sementes) usando Wilcoxon bicaudal, Holm-Bonferroni e tamanhos de efeito
    (``d_z``, ``r_rb``).

    Parâmetros:
        per_img_rows: Linhas de ``metricas_por_imagem.csv``.
        alpha: Nível de significância familiar (padrão: 0.05).
        metrics_to_test: Métricas a testar.
        compare_all_pairs: Se ``True``, testa todos os pares possíveis.

    Retorno:
        Lista de dicionários com resultados dos testes pareados.
    """
    # Mapeia: metodo_v -> config_key -> image_id -> {metric: mean_over_seeds}
    by_v_cfg_img: Dict[str, Dict[Tuple[str, ...], Dict[str, Dict[str, float]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    cfg_labels: Dict[Tuple[str, ...], str] = {}
    cfg_meta: Dict[Tuple[str, ...], dict] = {}

    grouped_raw: Dict[Tuple[str, Tuple[str, ...], str], List[dict]] = defaultdict(list)
    for r in per_img_rows:
        mv = str(r.get("metodo_v", "hsv")).strip()
        gk = config_group_key(r)
        img_id = str(r.get("image_id", "")).strip()
        if not img_id:
            continue
        grouped_raw[(mv, gk, img_id)].append(r)
        cfg_labels[gk] = config_display_label(r)
        cfg_meta[gk] = r

    for (mv, gk, img_id), rows in grouped_raw.items():
        vals_dict: Dict[str, float] = {}
        for mk in metrics_to_test:
            col = "erro_abs_contagem" if mk == "mae_contagem" else mk
            vs = [v for row in rows if (v := _to_float(row.get(col))) is not None]
            if vs:
                vals_dict[mk] = float(np.mean(vs))
        by_v_cfg_img[mv][gk][img_id] = vals_dict

    all_test_rows: List[dict] = []
    for mv, cfg_map in sorted(by_v_cfg_img.items()):
        cfg_keys = sorted(cfg_map.keys())
        if len(cfg_keys) < 2:
            continue

        # Seleciona pares relevantes (ou todos os pares se compare_all_pairs=True)
        pairs: List[Tuple[Tuple[str, ...], Tuple[str, ...], str]] = []
        if compare_all_pairs:
            for i in range(len(cfg_keys)):
                for j in range(i + 1, len(cfg_keys)):
                    pairs.append((cfg_keys[i], cfg_keys[j], "todos_os_pares"))
        else:
            # Prioriza comparar cada configuração SAM 3.1 contra outras arquiteturas no mesmo K,
            # contra SAM 3 no mesmo regime/K, e contra full_supervision
            sam31_keys = [k for k in cfg_keys if cfg_meta[k].get("modelo") in ("sam31", "sam3.1")]
            if not sam31_keys:
                sam31_keys = [cfg_keys[0]]

            seen_pairs = set()
            for k_a in sam31_keys:
                meta_a = cfg_meta[k_a]
                ka_k = _to_k_str(meta_a.get("k"))
                for k_b in cfg_keys:
                    if k_a == k_b:
                        continue
                    meta_b = cfg_meta[k_b]
                    kb_k = _to_k_str(meta_b.get("k"))
                    kb_reg = str(meta_b.get("regime", ""))
                    same_k = (ka_k == kb_k)
                    is_full = (kb_reg == "full_supervision")
                    is_sam3_eq = (
                        meta_b.get("modelo") == "sam3"
                        and meta_a.get("regime") == meta_b.get("regime")
                        and same_k
                    )
                    is_sam31_regime_cmp = (
                        meta_b.get("modelo") in ("sam31", "sam3.1")
                        and meta_a.get("regime") != meta_b.get("regime")
                        and (same_k or meta_b.get("regime") == "zero_shot_texto" or meta_a.get("regime") == "zero_shot_texto")
                    )
                    if same_k or is_full or is_sam3_eq or is_sam31_regime_cmp:
                        canon = (min(k_a, k_b), max(k_a, k_b))
                        if canon not in seen_pairs:
                            seen_pairs.add(canon)
                            fam = (
                                "sam31_vs_sam3"
                                if is_sam3_eq
                                else ("sam31_ablation_regime" if is_sam31_regime_cmp else "sam31_vs_baselines")
                            )
                            pairs.append((k_a, k_b, fam))

        for mk in metrics_to_test:
            family_rows: List[dict] = []
            for k_a, k_b, fam_tag in pairs:
                imgs_a = cfg_map[k_a]
                imgs_b = cfg_map[k_b]
                common_ids = sorted(set(imgs_a.keys()) & set(imgs_b.keys()))
                xa = [imgs_a[iid][mk] for iid in common_ids if mk in imgs_a[iid] and mk in imgs_b[iid]]
                yb = [imgs_b[iid][mk] for iid in common_ids if mk in imgs_a[iid] and mk in imgs_b[iid]]
                if len(xa) < 2:
                    continue

                stats_res = compute_paired_wilcoxon_and_effects(xa, yb)
                family_rows.append(
                    {
                        "metodo_v": mv,
                        "metrica": mk,
                        "familia_comparacao": fam_tag,
                        "modelo_a": cfg_labels[k_a],
                        "modelo_b": cfg_labels[k_b],
                        "n_pares": int(stats_res["n_pares"]),
                        "n_nao_nulos": int(stats_res["n_nao_nulos"]),
                        "media_a": round(float(stats_res["media_a"]), 6),
                        "media_b": round(float(stats_res["media_b"]), 6),
                        "diferenca_media_a_menos_b": round(float(stats_res["diferenca_media"]), 6),
                        "diferenca_mediana": round(float(stats_res["diferenca_mediana"]), 6),
                        "wilcoxon_stat": round(float(stats_res["wilcoxon_stat"]), 4),
                        "p_bruto": float(stats_res["p_bruto"]),
                        "cohen_d_pareado": round(float(stats_res["cohen_d_pareado"]), 6),
                        "rank_biserial_r": round(float(stats_res["rank_biserial_r"]), 6),
                        "magnitude_efeito_r": stats_res["magnitude_r"],
                    }
                )

            if family_rows:
                adj_p = holm_bonferroni_adjust([r["p_bruto"] for r in family_rows])
                for r, pa in zip(family_rows, adj_p):
                    r["p_bruto"] = round(float(r["p_bruto"]), 8)
                    r["p_holm"] = round(float(pa), 8)
                    r["significativo_holm"] = bool(pa < alpha)
                all_test_rows.extend(family_rows)

    return all_test_rows


# =============================================================================
# [EN] Label Localization & Series Helpers | [PT-BR] Localização de Rótulos e Séries
# =============================================================================
def _pick_representative_configs(
    agg_rows: Sequence[dict], metodo_v: str, max_series: int = 8
) -> List[Tuple[Tuple[str, ...], str]]:
    """
    [EN] Select top representative configurations by crop Recall for readable Q1 plots.

    Args:
        agg_rows: Aggregated configuration rows.
        metodo_v: Target vegetation-mask method ``V``.
        max_series: Maximum number of series to return.

    Returns:
        List of ``(group_key, display_label)`` tuples.

    [PT-BR] Seleciona séries representativas (maiores valores de Recall da cultura)
    para manter gráficos Q1 legíveis.

    Parâmetros:
        agg_rows: Linhas agregadas por configuração.
        metodo_v: Método de máscara de vegetação ``V``.
        max_series: Limite máximo de séries retornadas.

    Retorno:
        Lista de tuplas ``(chave_grupo, rotulo_exibicao)``.
    """
    candidates: List[Tuple[Tuple[str, ...], str, float]] = []
    seen = set()
    for r in agg_rows:
        if r.get("metodo_v") != metodo_v or r.get("categoria", "global") != "global":
            continue
        gk = config_group_key(r, include_k=False, include_v=True)
        if gk in seen:
            continue
        seen.add(gk)
        score = _to_float(r.get("recall_pixel_cultura_media")) or 0.0
        candidates.append((gk, f"{r.get('variante') or r.get('modelo')} ({r.get('regime')})", score))

    candidates.sort(key=lambda x: x[2], reverse=True)
    return [(gk, lbl) for gk, lbl, _ in candidates[:max_series]]


_REGIME_LABELS: Dict[str, Dict[str, str]] = {
    "ptbr": {
        "zero_shot_texto": "Zero-Shot (Texto)",
        "few_shot_exemplar": "Few-Shot (Exemplar)",
        "texto_mais_exemplar": "Few-Shot (Texto+Exemplar)",
        "few_shot": "Few-Shot",
        "full_supervision": "Supervisionado Completo (n=92)",
    },
    "en": {
        "zero_shot_texto": "Zero-Shot (Text)",
        "few_shot_exemplar": "Few-Shot (Exemplar)",
        "texto_mais_exemplar": "Few-Shot (Text+Exemplar)",
        "few_shot": "Few-Shot",
        "full_supervision": "Full Supervision (n=92)",
    },
}

_METRIC_LABELS: Dict[str, Dict[str, str]] = {
    "ptbr": {
        "recall_pixel_cultura": "Recall da Cultura",
        "iou_invasora_substituto": "IoU Substituto da Vegetação Invasora",
    },
    "en": {
        "recall_pixel_cultura": "Crop Recall",
        "iou_invasora_substituto": "Surrogate Weed IoU",
    },
}


_MODEL_SHORT_NAMES: Dict[str, str] = {
    "hibrido_yolo_sam": "YOLO11s+SAM3.1",
    "grounding_dino_sam": "Grounded-SAM",
    "mask_rcnn_r50_fpn": "Mask R-CNN",
    "unet_resnet34": "U-Net (R34)",
    "sam31": "SAM 3.1",
    "sam3": "SAM 3",
}


def _short_model_name(modelo: str, variante: str = "") -> str:
    """
    [EN] Return an unambiguous concise model/architecture name for figure legends.

    Args:
        modelo: Internal model key.
        variante: Optional backbone/variant string fallback.

    Returns:
        Short display name.

    [PT-BR] Retorna nome legível e inequívoco de modelo/arquitetura para gráficos.

    Parâmetros:
        modelo: Identificador interno do modelo.
        variante: Variante/backbone opcional para fallback.

    Retorno:
        Nome curto para exibição em legendas.
    """
    m = str(modelo or "").strip()
    if m in _MODEL_SHORT_NAMES:
        return _MODEL_SHORT_NAMES[m]
    v = str(variante or "").strip()
    if v:
        return v.split("/")[-1]
    return m


def _normalize_lang(lang: str) -> str:
    """
    [EN] Normalize a language identifier to either ``"ptbr"`` or ``"en"``.

    Args:
        lang: Language code string.

    Returns:
        Normalized language key (``"ptbr"`` or ``"en"``).

    [PT-BR] Normaliza identificador de idioma para ``'ptbr'`` ou ``'en'``.

    Parâmetros:
        lang: String de idioma.

    Retorno:
        Chave normalizada (``'ptbr'`` ou ``'en'``).
    """
    norm = str(lang or "ptbr").strip().lower().replace("-", "_")
    return "en" if norm.startswith("en") else "ptbr"


def _format_regime_label(regime: str, lang: str = "ptbr") -> str:
    """
    [EN] Translate an internal experimental regime identifier into PT-BR or EN.

    Args:
        regime: Internal regime key (e.g., ``"few_shot_exemplar"``).
        lang: Target language code (``"ptbr"`` or ``"en"``).

    Returns:
        Localized human-readable regime label.

    [PT-BR] Traduz identificador interno de regime experimental para PT-BR ou EN.

    Parâmetros:
        regime: Chave interna do regime.
        lang: Idioma alvo (``'ptbr'`` ou ``'en'``).

    Retorno:
        Rótulo traduzido.
    """
    lkey = _normalize_lang(lang)
    return _REGIME_LABELS[lkey].get(str(regime), str(regime).replace("_", " "))


def _format_metric_label(metric: str, lang: str = "ptbr") -> str:
    """
    [EN] Translate an internal metric column name into a clean axis label (PT-BR/EN).

    Args:
        metric: Internal metric key.
        lang: Target language code (``"ptbr"`` or ``"en"``).

    Returns:
        Localized axis label string.

    [PT-BR] Traduz nome interno de métrica para rótulo de eixo limpo em PT-BR ou EN.

    Parâmetros:
        metric: Chave interna da métrica.
        lang: Idioma alvo (``'ptbr'`` ou ``'en'``).

    Retorno:
        Rótulo de eixo localizado.
    """
    lkey = _normalize_lang(lang)
    return _METRIC_LABELS[lkey].get(str(metric), str(metric).replace("_", " ").capitalize())


# =============================================================================
# [EN] Q1 Publication Figures (300 DPI) | [PT-BR] Figuras Científicas Q1 (300 DPI)
# =============================================================================
def plot_learning_curves(
    agg_rows: Sequence[dict],
    output_path: Path,
    metodo_v: str = "hsv",
    dpi: int = 300,
    lang: str = "ptbr",
) -> Optional[Path]:
    """
    [EN] Figure 1 (300 DPI): Few-shot learning curves (Performance vs. K) showing
    mean lines, 95% stratified bootstrap CI bands (fallback: Mean ± SD across seeds),
    and horizontal reference lines for canonical SAM 3.1 Zero-Shot (``"sunpatiens plant"``)
    and best full-supervision baseline (n = 92), without embedded titles.

    Args:
        agg_rows: Cross-seed aggregated rows.
        output_path: Destination PNG file path.
        metodo_v: Vegetation-mask method ``V`` (default: ``"hsv"``).
        dpi: Export resolution in dots per inch (default: ``300``).
        lang: Output language (``"ptbr"`` or ``"en"``).

    Returns:
        ``output_path`` on success, or ``None`` if no matching rows exist.

    [PT-BR] Figura 1 (300 DPI): Curvas de aprendizado (Desempenho x K) com média e
    bandas de IC 95% via bootstrap (com fallback para Média ± DP entre sementes) e
    linhas horizontais de referência para Zero-Shot canônico do SAM 3.1
    (``"sunpatiens plant"``) e melhor modelo de supervisão completa (n=92), sem título.

    Parâmetros:
        agg_rows: Linhas agregadas entre sementes.
        output_path: Caminho PNG de saída.
        metodo_v: Método de máscara ``V`` (padrão: ``"hsv"``).
        dpi: Resolução da figura em DPI (padrão: 300).
        lang: Idioma dos rótulos (``"ptbr"`` ou ``"en"``).

    Retorno:
        ``output_path`` em sucesso ou ``None`` se não houver dados.
    """
    rows_v = [
        r for r in agg_rows if r.get("metodo_v") == metodo_v and r.get("categoria", "global") == "global"
    ]
    if not rows_v:
        return None

    lkey = _normalize_lang(lang)
    configure_q1_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=dpi)
    if lkey == "ptbr":
        panels = [
            ("recall_pixel_cultura", "(a) Recall da Cultura"),
            ("iou_invasora_substituto", "(b) IoU Substituto da Vegetação Invasora"),
        ]
        xlabel_txt = "Número de Exemplares Few-Shot (K)"
        best_zs_prefix = "Melhor Zero-Shot"
        best_full_prefix = "Melhor Full n=92"
    else:
        panels = [
            ("recall_pixel_cultura", "(a) Crop Recall"),
            ("iou_invasora_substituto", "(b) Surrogate Weed IoU"),
        ]
        xlabel_txt = "Number of Few-Shot Exemplars (K)"
        best_zs_prefix = "Best Zero-Shot"
        best_full_prefix = "Best Full n=92"

    # Agrupa séries few-shot (com K numérico) vs referências horizontais (K vazio)
    fewshot_series: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    ref_lines: List[dict] = []
    for r in rows_v:
        k_val = _to_float(r.get("k"))
        if k_val is not None:
            key = (str(r.get("modelo", "")), str(r.get("variante", "")), str(r.get("regime", "")))
            fewshot_series[key].append(r)
        else:
            ref_lines.append(r)

    zs_summary_parts: List[str] = []
    zs_prefix_used: str = best_zs_prefix
    full_summary_parts: List[str] = []
    zs_handle = None
    full_handle = None
    series_handles: Dict[str, Any] = {}

    for ax_idx, (ax, (metric, panel_ylabel)) in enumerate(zip(axes, panels)):
        panel_tag = "(a)" if ax_idx == 0 else "(b)"
        color_idx = 0
        # Séries com K
        for (mod, var, reg), s_rows in sorted(fewshot_series.items()):
            s_rows_sorted = sorted(s_rows, key=lambda x: _to_float(x.get("k")) or 0.0)
            pts: List[Tuple[float, float, float, float]] = []
            for x in s_rows_sorted:
                k_v = _to_float(x.get("k"))
                m_v = _to_float(x.get(f"{metric}_media"))
                if k_v is None or m_v is None:
                    continue
                d_v = _to_float(x.get(f"{metric}_dp")) or 0.0
                ci_lo = _to_float(x.get(f"{metric}_ic95_inf"))
                ci_hi = _to_float(x.get(f"{metric}_ic95_sup"))
                if ci_lo is None or ci_hi is None:
                    ci_lo = m_v - d_v
                    ci_hi = m_v + d_v
                ci_lo = max(0.0, min(1.0, ci_lo))
                ci_hi = max(0.0, min(1.0, ci_hi))
                pts.append((k_v, m_v, ci_lo, ci_hi))
            if not pts:
                continue
            kx, ym, ylo, yhi = zip(*pts)
            color = Q1_PALETTE[color_idx % len(Q1_PALETTE)]
            color_idx += 1
            short_var = _short_model_name(mod, var)
            label = f"{short_var} ({_format_regime_label(reg, lkey)})"
            (line_obj,) = ax.plot(
                kx,
                ym,
                marker="o",
                linewidth=2.0,
                markersize=5.2,
                color=color,
                label=label,
            )
            ax.fill_between(kx, ylo, yhi, color=color, alpha=0.14, linewidth=0.0)
            if label not in series_handles:
                series_handles[label] = line_obj

        # Linhas horizontais de referência (Zero-Shot canônico e Full-Supervision)
        canonical_zs = next(
            (
                r
                for r in ref_lines
                if str(r.get("modelo", "")).strip() == "sam31"
                and str(r.get("regime", "")).strip() == "zero_shot_texto"
                and str(r.get("prompt", "")).strip().lower() == "sunpatiens plant"
                and _to_float(r.get(f"{metric}_media")) is not None
            ),
            None,
        )
        is_canonical_zs = canonical_zs is not None
        best_zs = (
            canonical_zs
            if is_canonical_zs
            else max(
                (
                    r
                    for r in ref_lines
                    if "zero_shot" in str(r.get("regime", ""))
                    and _to_float(r.get(f"{metric}_media")) is not None
                ),
                key=lambda r: _to_float(r.get(f"{metric}_media")) or -1.0,
                default=None,
            )
        )
        best_full = max(
            (r for r in ref_lines if "full" in str(r.get("regime", "")) and _to_float(r.get(f"{metric}_media")) is not None),
            key=lambda r: _to_float(r.get(f"{metric}_media")) or -1.0,
            default=None,
        )
        if best_zs is not None:
            val_zs = _to_float(best_zs.get(f"{metric}_media"))
            if val_zs is not None:
                zs_name = _short_model_name(str(best_zs.get("modelo", "")), str(best_zs.get("variante", "")))
                hline_zs = ax.axhline(
                    val_zs,
                    linestyle="--",
                    linewidth=1.5,
                    color="#333333",
                )
                if zs_handle is None:
                    zs_handle = hline_zs
                if is_canonical_zs:
                    zs_prefix_used = 'SAM 3.1 Zero-Shot ("sunpatiens plant")'
                    zs_summary_parts.append(f"{panel_tag} {val_zs:.3f}")
                else:
                    zs_prefix_used = best_zs_prefix
                    zs_summary_parts.append(f"{panel_tag} {zs_name}: {val_zs:.3f}")
        if best_full is not None:
            val_full = _to_float(best_full.get(f"{metric}_media"))
            if val_full is not None:
                full_name = _short_model_name(str(best_full.get("modelo", "")), str(best_full.get("variante", "")))
                hline_full = ax.axhline(
                    val_full,
                    linestyle=":",
                    linewidth=1.7,
                    color="#882255",
                )
                if full_handle is None:
                    full_handle = hline_full
                full_summary_parts.append(f"{panel_tag} {full_name}: {val_full:.3f}")

        ax.set_xlabel(xlabel_txt)
        ax.set_ylabel(panel_ylabel)
        ax.set_xticks([1, 3, 5, 10, 20])
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.35)

    legend_handles: List[Any] = list(series_handles.values())
    legend_labels: List[str] = list(series_handles.keys())
    if zs_handle is not None and zs_summary_parts:
        legend_handles.append(zs_handle)
        legend_labels.append(f"{zs_prefix_used} ({'; '.join(zs_summary_parts)})")
    if full_handle is not None and full_summary_parts:
        legend_handles.append(full_handle)
        legend_labels.append(f"{best_full_prefix} ({'; '.join(full_summary_parts)})")

    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=3,
            fontsize=8,
            frameon=True,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_iou_sensitivity_curve(
    f1_iou_rows: Sequence[dict],
    output_path: Path,
    escopo: str = "global",
    dpi: int = 300,
    lang: str = "ptbr",
) -> Optional[Path]:
    """
    [EN] Figure 2 (300 DPI): Instance F1 sensitivity curve across IoU thresholds
    from 0.50 to 0.95 (step 0.05), plotting up to 8 top curves with ±1 SD bands.

    Args:
        f1_iou_rows: Rows from ``curva_f1_iou.csv``.
        output_path: Destination PNG path.
        escopo: Scope filter (``"global"``, ``"baixa"``, ``"media"``, or ``"alta"``).
        dpi: Export resolution in DPI (default: ``300``).
        lang: Output language (``"ptbr"`` or ``"en"``).

    Returns:
        ``output_path`` on success, or ``None`` if no matching rows exist.

    [PT-BR] Figura 2 (300 DPI): Curva de sensibilidade de F1 em múltiplos limiares
    de IoU (0.50 a 0.95 passo 0.05), exibindo até 8 curvas principais sem título interno.

    Parâmetros:
        f1_iou_rows: Linhas de ``curva_f1_iou.csv``.
        output_path: Caminho PNG de saída.
        escopo: Escopo avaliado (``"global"`` ou estrato do Grupo D).
        dpi: Resolução em DPI (padrão: 300).
        lang: Idioma dos rótulos (``"ptbr"`` ou ``"en"``).

    Retorno:
        ``output_path`` em sucesso ou ``None`` se vazio.
    """
    sub = [r for r in f1_iou_rows if str(r.get("escopo", "global")) == escopo]
    if not sub:
        return None

    lkey = _normalize_lang(lang)
    configure_q1_matplotlib_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=dpi)

    # Agrupa por (_short_model_name, regime, k) sobre sementes e prompts
    grouped: Dict[Tuple[str, str, str], Dict[float, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in sub:
        mod = _short_model_name(str(r.get("modelo") or ""), str(r.get("variante") or ""))
        reg = str(r.get("regime", ""))
        k_s = _to_k_str(r.get("k"))
        thr = _to_float(r.get("iou_threshold"))
        f1v = _to_float(r.get("f1_inst"))
        if thr is not None and f1v is not None:
            grouped[(mod, reg, k_s)][round(thr, 2)].append(f1v)

    # Seleciona até 8 curvas mais representativas por F1@0.50
    ranked = sorted(
        grouped.items(),
        key=lambda item: float(np.mean(item[1].get(0.50, [0.0]))),
        reverse=True,
    )[:8]

    for idx, ((mod, reg, k_s), thr_map) in enumerate(ranked):
        xs = sorted(thr_map.keys())
        ys = np.asarray([np.mean(thr_map[x]) for x in xs], dtype=np.float64)
        sds = np.asarray(
            [np.std(thr_map[x], ddof=1) if len(thr_map[x]) > 1 else 0.0 for x in xs],
            dtype=np.float64,
        )
        color = Q1_PALETTE[idx % len(Q1_PALETTE)]
        reg_lbl = _format_regime_label(reg, lkey)
        lbl = f"{mod} | {reg_lbl}" + (f" K={k_s}" if k_s else "")
        ax.plot(xs, ys, marker="s", markersize=4.5, linewidth=2.0, color=color, label=lbl)
        if np.any(sds > 0):
            ax.fill_between(xs, np.clip(ys - sds, 0.0, 1.0), np.clip(ys + sds, 0.0, 1.0), color=color, alpha=0.14)

    if lkey == "ptbr":
        ax.set_xlabel("Limiar de IoU")
        ax.set_ylabel("F1-Score de Instâncias (Média ± DP)")
    else:
        ax.set_xlabel("IoU Threshold")
        ax.set_ylabel("Instance F1-Score (Mean ± SD)")
    ax.set_xlim(0.48, 0.97)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_recall_precision_tradeoff(
    tradeoff_rows: Sequence[dict],
    per_exp_rows: Sequence[dict],
    output_path: Path,
    metodo_v: str = "hsv",
    dpi: int = 300,
    lang: str = "ptbr",
) -> Optional[Path]:
    """
    [EN] Figure 3 (300 DPI): Trade-off curve between Crop Recall (phytotoxicity
    protection) and Surrogate Weed Precision across confidence thresholds,
    highlighting each model's validation-calibrated operating point.

    Args:
        tradeoff_rows: Rows from ``curva_tradeoff_confianca.csv``.
        per_exp_rows: Rows from ``metricas_por_experimento.csv`` (operating points).
        output_path: Destination PNG path.
        metodo_v: Vegetation-mask method ``V`` (default: ``"hsv"``).
        dpi: Export resolution in DPI (default: ``300``).
        lang: Output language (``"ptbr"`` or ``"en"``).

    Returns:
        ``output_path`` on success, or ``None`` if no matching rows exist.

    [PT-BR] Figura 3 (300 DPI): Curva de trade-off ``Recall_cultura x Precisão_invasora``
    ao variar o limiar de confiança, destacando o ponto calibrado em validação.

    Parâmetros:
        tradeoff_rows: Linhas de ``curva_tradeoff_confianca.csv``.
        per_exp_rows: Linhas de ``metricas_por_experimento.csv`` (pontos de operação).
        output_path: Caminho PNG de saída.
        metodo_v: Método de máscara ``V`` (padrão: ``"hsv"``).
        dpi: Resolução em DPI (padrão: 300).
        lang: Idioma dos rótulos (``"ptbr"`` ou ``"en"``).

    Retorno:
        ``output_path`` em sucesso ou ``None`` se vazio.
    """
    sub = [r for r in tradeoff_rows if str(r.get("metodo_v", "")) == metodo_v]
    if not sub:
        return None

    lkey = _normalize_lang(lang)
    configure_q1_matplotlib_style()
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=dpi)

    grouped: Dict[Tuple[str, str, str], Dict[float, List[Tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in sub:
        mod = _short_model_name(str(r.get("modelo") or ""), str(r.get("variante") or ""))
        reg = str(r.get("regime", ""))
        k_s = _to_k_str(r.get("k"))
        ct = _to_float(r.get("conf_threshold"))
        rc = _to_float(r.get("recall_pixel_cultura"))
        pw = _to_float(r.get("precisao_invasora_substituta"))
        if ct is not None and rc is not None and pw is not None:
            grouped[(mod, reg, k_s)][round(ct, 3)].append((rc, pw))

    op_points: Dict[Tuple[str, str, str], List[Tuple[float, float]]] = defaultdict(list)
    for r in per_exp_rows:
        if str(r.get("metodo_v", "")) != metodo_v:
            continue
        rc = _to_float(r.get("recall_pixel_cultura"))
        pw = _to_float(r.get("precisao_invasora_substituta"))
        if rc is not None and pw is not None:
            mod_var = _short_model_name(str(r.get("modelo") or ""), str(r.get("variante") or ""))
            op_points[(mod_var, str(r.get("regime", "")), _to_k_str(r.get("k")))].append(
                (rc, pw)
            )

    ranked = sorted(grouped.items(), key=lambda item: max(np.mean([p[0] for p in v]) for v in item[1].values()), reverse=True)[:8]

    for idx, (key, thr_map) in enumerate(ranked):
        mod, reg, k_s = key
        cts = sorted(thr_map.keys())
        recs = [float(np.mean([p[0] for p in thr_map[c]])) for c in cts]
        precs_w = [float(np.mean([p[1] for p in thr_map[c]])) for c in cts]
        color = Q1_PALETTE[idx % len(Q1_PALETTE)]
        reg_lbl = _format_regime_label(reg, lkey)
        lbl = f"{mod} | {reg_lbl}" + (f" K={k_s}" if k_s else "")
        ax.plot(recs, precs_w, marker=".", linewidth=2.0, color=color, label=lbl)

        if key in op_points:
            op_r = float(np.mean([p[0] for p in op_points[key]]))
            op_p = float(np.mean([p[1] for p in op_points[key]]))
            ax.scatter([op_r], [op_p], s=75, color=color, edgecolor="black", linewidth=1.0, zorder=5)

    if lkey == "ptbr":
        ax.set_xlabel("Recall da Cultura (SunPatiens) — Proteção contra Fitotoxicidade")
        ax.set_ylabel("Precisão Substituta da Vegetação Invasora")
        note_txt = "Marcadores destacados = limiar calibrado na validação"
    else:
        ax.set_xlabel("Crop Recall (SunPatiens) — Phytotoxicity Protection")
        ax.set_ylabel("Surrogate Weed Precision")
        note_txt = "Highlighted markers = validation-calibrated threshold"
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8)
    ax.annotate(
        note_txt,
        xy=(0.02, 0.96),
        xycoords="axes fraction",
        fontsize=8,
        color="#444444",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_accuracy_latency_pareto(
    agg_rows: Sequence[dict],
    output_path: Path,
    metodo_v: str = "hsv",
    accuracy_metric: str = "recall_pixel_cultura",
    dpi: int = 300,
    lang: str = "ptbr",
) -> Optional[Path]:
    """
    [EN] Figure 4 (300 DPI): Accuracy vs. Inference Latency Pareto frontier.
    Encodes model group via marker/color, peak VRAM via marker area, switches to a
    log x-axis when latency spans >8x, and uses deterministic collision-avoiding
    label placement.

    Args:
        agg_rows: Cross-seed aggregated rows.
        output_path: Destination PNG path.
        metodo_v: Vegetation-mask method ``V`` (default: ``"hsv"``).
        accuracy_metric: Y-axis metric key (default: ``"recall_pixel_cultura"``).
        dpi: Export resolution in DPI (default: ``300``).
        lang: Output language (``"ptbr"`` or ``"en"``).

    Returns:
        ``output_path`` on success, or ``None`` if no valid latency/accuracy points exist.

    [PT-BR] Figura 4 (300 DPI): Gráfico de Pareto Acurácia x Latência (ms/imagem),
    com posicionamento determinístico anti-sobreposição e sem título interno.

    Parâmetros:
        agg_rows: Linhas agregadas entre sementes.
        output_path: Caminho PNG de saída.
        metodo_v: Método de máscara ``V`` (padrão: ``"hsv"``).
        accuracy_metric: Métrica do eixo Y (padrão: ``"recall_pixel_cultura"``).
        dpi: Resolução em DPI (padrão: 300).
        lang: Idioma dos rótulos (``"ptbr"`` ou ``"en"``).

    Retorno:
        ``output_path`` em sucesso ou ``None`` se não houver pontos válidos.
    """
    rows_v = [
        r for r in agg_rows if r.get("metodo_v") == metodo_v and r.get("categoria", "global") == "global"
    ]
    pts: List[dict] = []
    for r in rows_v:
        lat = _to_float(r.get("latencia_media_ms_media"))
        acc = _to_float(r.get(f"{accuracy_metric}_media"))
        vram = _to_float(r.get("vram_pico_mb_media")) or 1024.0
        if lat is not None and acc is not None and lat > 0:
            short = _short_model_name(str(r.get("modelo", "")), str(r.get("variante", "")))
            pts.append({"row": r, "lat": lat, "acc": acc, "vram": vram, "short": short})

    if not pts:
        return None

    lkey = _normalize_lang(lang)
    configure_q1_matplotlib_style()
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=dpi)

    group_markers = {"A": "D", "B": "o", "C": "^"}
    group_colors = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73"}

    frontier_idx = set(compute_pareto_frontier([(p["lat"], p["acc"]) for p in pts]))
    annotate_all = len(pts) <= 15

    # Escolhe melhor ponto por arquitetura distinta para evitar excesso de rótulos repetidos
    best_per_model: Dict[str, int] = {}
    for idx_p, item in enumerate(pts):
        m_key = item["short"]
        if m_key not in best_per_model or item["acc"] > pts[best_per_model[m_key]]["acc"]:
            best_per_model[m_key] = idx_p

    if annotate_all:
        raw_annotate = list(range(len(pts)))
    else:
        raw_annotate = sorted(
            frontier_idx | set(best_per_model.values()),
            key=lambda i: (-pts[i]["acc"], pts[i]["lat"]),
        )

    key_models = {
        "SAM 3.1",
        "SAM 3",
        "yolov8s-seg",
        "yolo11s-seg",
        "Mask R-CNN",
        "U-Net (R34)",
        "yoloe-11s-seg",
        "Grounded-SAM",
        "YOLO11s+SAM3.1",
    }
    selected_idx: List[int] = []
    for idx_p in raw_annotate:
        p = pts[idx_p]
        is_key = p["short"] in key_models
        if not is_key and any(
            abs(math.log10(p["lat"]) - math.log10(pts[j]["lat"])) < 0.06
            and abs(p["acc"] - pts[j]["acc"]) < 0.015
            for j in selected_idx
        ):
            continue
        selected_idx.append(idx_p)

    for item in pts:
        r = item["row"]
        grp = str(r.get("grupo", "A")).upper()
        marker = group_markers.get(grp, "o")
        color = group_colors.get(grp, "#555555")
        size = max(55.0, min(260.0, item["vram"] / 40.0))
        ax.scatter(
            item["lat"],
            item["acc"],
            s=size,
            marker=marker,
            color=color,
            alpha=0.82,
            edgecolor="black",
            linewidth=0.7,
        )

    lats = [p["lat"] for p in pts]
    use_log = max(lats) / max(1e-3, min(lats)) > 8.0
    if use_log:
        ax.set_xscale("log")
        x_min, x_max = min(lats) * 0.80, max(lats) * 1.28
        log_min, log_max = math.log10(x_min), math.log10(x_max)
    else:
        x_min, x_max = min(lats) * 0.90, max(lats) * 1.12
        log_min, log_max = x_min, x_max
    y_max = 1.12
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0.0, y_max)

    def _to_norm(lat_val: float, acc_val: float) -> Tuple[float, float]:
        """
        [EN] Map a data point ``(latency_ms, accuracy)`` into normalized axis ``[0, 1]^2``.

        Args:
            lat_val: Mean latency in ms (log-transformed when ``use_log`` is True).
            acc_val: Accuracy metric value in ``[0, y_max]``.

        Returns:
            Normalized coordinates ``(ux, uy)``.

        [PT-BR] Converte ``(latencia_ms, acuracia)`` para coordenadas normalizadas ``[0, 1]^2``.

        Parâmetros:
            lat_val: Latência média em ms.
            acc_val: Valor da métrica de acurácia.

        Retorno:
            Tupla normalizada ``(ux, uy)``.
        """
        xv = math.log10(lat_val) if use_log else lat_val
        ux = (xv - log_min) / max(1e-9, log_max - log_min)
        uy = acc_val / y_max
        return ux, uy

    # Obstáculos dos pontos plotados (em coordenadas normalizadas do eixo)
    point_coords = [_to_norm(p["lat"], p["acc"]) for p in pts]
    plot_w_pt, plot_h_pt = 420.0, 290.0
    placed_boxes: List[Tuple[float, float, float, float]] = []

    # Candidatos escalonados (dx_pt, dy_pt) para acomodar rótulos no topo ou em torno do aglomerado
    candidate_offsets: List[Tuple[float, float]] = [
        (8, 6), (-8, 6), (10, -10), (-10, -10),
        (0, 16), (0, -16), (20, 14), (-20, 14),
        (24, -14), (-24, -14), (-48, 22), (48, 22),
        (-28, 30), (28, 30), (0, 34), (-62, 12), (62, 12),
        (-55, -24), (55, -24), (-80, 34), (80, 34),
        (-40, 44), (40, 44), (0, 48), (-92, 18), (92, 18),
        (-75, -36), (75, -36), (-105, 42), (105, 42),
    ]

    for idx_p in selected_idx:
        item = pts[idx_p]
        r = item["row"]
        k_s = _to_k_str(r.get("k"))
        txt = f"{item['short']}" + (f" K={k_s}" if k_s else "")
        ux0, uy0 = _to_norm(item["lat"], item["acc"])
        bw = (len(txt) * 4.5 + 8.0) / plot_w_pt
        bh = 12.5 / plot_h_pt

        best_off = (8.0, 6.0)
        best_cost = float("inf")
        for dx_pt, dy_pt in candidate_offsets:
            dux = dx_pt / plot_w_pt
            duy = dy_pt / plot_h_pt
            # Mantém ancoragem horizontal consistente conforme sinal de dx
            if dx_pt >= 6:
                bx0, bx1 = ux0 + dux, ux0 + dux + bw
            elif dx_pt <= -6:
                bx0, bx1 = ux0 + dux - bw, ux0 + dux
            else:
                bx0, bx1 = ux0 + dux - 0.5 * bw, ux0 + dux + 0.5 * bw
            by0 = uy0 + duy - 0.5 * bh
            by1 = uy0 + duy + 0.5 * bh

            # Penalidade severa se sair dos limites do gráfico ou cair sobre a legenda (lower right)
            oob = (
                max(0.0, 0.015 - bx0)
                + max(0.0, bx1 - 0.985)
                + max(0.0, 0.02 - by0)
                + max(0.0, by1 - 0.985)
            )
            legend_hit = 1.0 if (bx1 > 0.62 and by0 < 0.24) else 0.0

            box_overlap = 0.0
            for ox0, oy0, ox1, oy1 in placed_boxes:
                ix = max(0.0, min(bx1, ox1) - max(bx0, ox0))
                iy = max(0.0, min(by1, oy1) - max(by0, oy0))
                box_overlap += ix * iy

            pt_overlap = 0.0
            pad_x, pad_y = 6.0 / plot_w_pt, 6.0 / plot_h_pt
            for px, py in point_coords:
                if (bx0 - pad_x) <= px <= (bx1 + pad_x) and (by0 - pad_y) <= py <= (by1 + pad_y):
                    pt_overlap += 1.0

            dist_cost = math.hypot(dx_pt, dy_pt) * 0.001
            cost = 50.0 * oob + 20.0 * legend_hit + 1000.0 * box_overlap + 0.35 * pt_overlap + dist_cost
            if cost < best_cost:
                best_cost = cost
                best_off = (dx_pt, dy_pt)
                best_box = (bx0, by0, bx1, by1)

        placed_boxes.append(best_box)
        dx_f, dy_f = best_off
        ha = "left" if dx_f >= 6 else ("right" if dx_f <= -6 else "center")
        arrow_kw = (
            {"arrowstyle": "-", "color": "#666666", "lw": 0.65, "alpha": 0.8}
            if math.hypot(dx_f, dy_f) > 12.0
            else None
        )
        ax.annotate(
            txt,
            (item["lat"], item["acc"]),
            textcoords="offset points",
            xytext=(dx_f, dy_f),
            ha=ha,
            va="center",
            fontsize=7.2,
            color="#222222",
            arrowprops=arrow_kw,
        )

    pareto_label = "Fronteira de Pareto" if lkey == "ptbr" else "Pareto Frontier"
    if frontier_idx:
        ordered_f = sorted(frontier_idx, key=lambda i: pts[i]["lat"])
        fx = [pts[i]["lat"] for i in ordered_f]
        fy = [pts[i]["acc"] for i in ordered_f]
        ax.plot(fx, fy, linestyle="--", linewidth=1.8, color="#111111", label=pareto_label)

    # Legenda limpa dos grupos
    group_legend = (
        ("A", "Grupo A (SAM 3 / SAM 3.1)"),
        ("B", "Grupo B (Supervisionados)"),
        ("C", "Grupo C (Open-Vocab / Híbridos)"),
    ) if lkey == "ptbr" else (
        ("A", "Group A (SAM 3 / SAM 3.1)"),
        ("B", "Group B (Supervised)"),
        ("C", "Group C (Open-Vocab / Hybrid)"),
    )
    for grp, lbl in group_legend:
        if any(str(p["row"].get("grupo", "")).upper() == grp for p in pts):
            ax.scatter([], [], s=75, marker=group_markers[grp], color=group_colors[grp], edgecolor="black", label=lbl)

    metric_lbl = _format_metric_label(accuracy_metric, lkey)
    if lkey == "ptbr":
        ax.set_xlabel("Latência Média por Imagem (ms) — Menor é Melhor")
        ax.set_ylabel(f"{metric_lbl} — Maior é Melhor")
    else:
        ax.set_xlabel("Mean Latency per Image (ms) — Lower is Better")
        ax.set_ylabel(f"{metric_lbl} — Higher is Better")
    ax.grid(True, which="both", linestyle="--", alpha=0.32)
    ax.legend(loc="lower right", fontsize=8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_group_d_strata(
    agg_group_d: Sequence[dict],
    output_path: Path,
    metodo_v: str = "hsv",
    dpi: int = 300,
    lang: str = "ptbr",
) -> Optional[Path]:
    """
    [EN] Figure 5 (300 DPI): Group D weed-infestation stratification (Low <3%,
    Medium 3–7%, High >7%), contrasting Crop Recall and Crop-to-Weed Leakage
    ``L_{c->w}`` (%) across representative foundation and supervised baselines.

    Args:
        agg_group_d: Aggregated Group D stratum rows.
        output_path: Destination PNG path.
        metodo_v: Vegetation-mask method ``V`` (default: ``"hsv"``).
        dpi: Export resolution in DPI (default: ``300``).
        lang: Output language (``"ptbr"`` or ``"en"``).

    Returns:
        ``output_path`` on success, or ``None`` if no matching rows exist.

    [PT-BR] Figura 5 (300 DPI): Desempenho desagregado nos estratos do Grupo D
    (Baixa, Média e Alta), confrontando Recall da Cultura e Vazamento
    Cultura→Invasora (``L_{c->w}``) sem título interno na imagem.

    Parâmetros:
        agg_group_d: Linhas agregadas por estrato do Grupo D.
        output_path: Caminho PNG de saída.
        metodo_v: Método de máscara ``V`` (padrão: ``"hsv"``).
        dpi: Resolução em DPI (padrão: 300).
        lang: Idioma dos rótulos (``"ptbr"`` ou ``"en"``).

    Retorno:
        ``output_path`` em sucesso ou ``None`` se vazio.
    """
    rows_v = [r for r in agg_group_d if str(r.get("metodo_v", "")) == metodo_v]
    if not rows_v:
        return None

    lkey = _normalize_lang(lang)
    configure_q1_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=dpi)

    series_specs = [
        ("sam31", "zero_shot_texto", None, "sunpatiens plant", "SAM 3.1 Zero-Shot (T)", "#332288", "D", "--"),
        ("sam31", "few_shot_exemplar", 3.0, None, "SAM 3.1 Few-Shot (I, K=3)", "#0072B2", "o", "-"),
        ("sam31", "texto_mais_exemplar", 10.0, "sunpatiens plant", "SAM 3.1 Few-Shot (T+I, K=10)", "#56B4E9", "^", "-"),
        ("yolo11s-seg", "few_shot", 5.0, None, "yolo11s-seg Few-Shot (K=5)", "#D55E00", "s", "-"),
        ("yolo11s-seg", "few_shot", 20.0, None, "yolo11s-seg Few-Shot (K=20)", "#E69F00", "v", "-"),
        (
            "yolo11s-seg",
            "full_supervision",
            None,
            None,
            "yolo11s-seg Supervisionado (n=92)" if lkey == "ptbr" else "yolo11s-seg Full Supervision (n=92)",
            "#009E73",
            "P",
            ":",
        ),
        (
            "unet_resnet34",
            "full_supervision",
            None,
            None,
            "U-Net (R34) Supervisionado (n=92)" if lkey == "ptbr" else "U-Net (R34) Full Supervision (n=92)",
            "#882255",
            "X",
            ":",
        ),
    ]

    x_ticks = [0, 1, 2]
    x_labels = (
        ["Baixa (<3%)", "Média (3–7%)", "Alta (>7%)"]
        if lkey == "ptbr"
        else ["Low (<3%)", "Medium (3–7%)", "High (>7%)"]
    )
    xlabel_txt = (
        "Estrato de Densidade Invasora (Grupo D)"
        if lkey == "ptbr"
        else "Weed Infestation Tier (Group D)"
    )

    legend_handles: List[Any] = []
    legend_labels: List[str] = []

    for ax_idx, (ax, metric_key, scale, ylabel_txt) in enumerate(
        (
            (axes[0], "recall_pixel_cultura_media", 1.0, "(a) Recall da Cultura" if lkey == "ptbr" else "(a) Crop Recall"),
            (axes[1], "vazamento_cultura_invasora_media", 100.0, "(b) Vazamento Cultura→Invasora (%)" if lkey == "ptbr" else "(b) Crop-to-Weed Leakage (%)"),
        )
    ):
        for mod, reg, k_tgt, pr_tgt, lbl, col, mk, ls in series_specs:
            ys: List[Optional[float]] = []
            for cat in CATEGORIES:
                matched = []
                for r in rows_v:
                    if str(r.get("categoria", "")).lower() != cat:
                        continue
                    if str(r.get("modelo", "")) != mod or str(r.get("regime", "")) != reg:
                        continue
                    rk = _to_float(r.get("k"))
                    if k_tgt is None and rk is not None:
                        continue
                    if k_tgt is not None and (rk is None or abs(rk - k_tgt) > 1e-6):
                        continue
                    if pr_tgt is not None and str(r.get("prompt") or "") != pr_tgt:
                        continue
                    matched.append(r)
                val = _to_float(matched[0].get(metric_key)) if matched else None
                ys.append(val * scale if val is not None else None)

            valid = [(x, y) for x, y in zip(x_ticks, ys) if y is not None]
            if not valid:
                continue
            vx, vy = zip(*valid)
            line_obj, = ax.plot(
                vx,
                vy,
                marker=mk,
                linestyle=ls,
                linewidth=2.1,
                markersize=6.2,
                color=col,
                label=lbl,
            )
            if ax_idx == 0:
                legend_handles.append(line_obj)
                legend_labels.append(lbl)

        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel(xlabel_txt)
        ax.set_ylabel(ylabel_txt)
        ax.set_xlim(-0.2, 2.2)
        if ax_idx == 0:
            ax.set_ylim(0.35, 1.03)
        else:
            ax.set_ylim(-1.5, 55.0)
        ax.grid(True, linestyle="--", alpha=0.35)

    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=3,
            fontsize=8,
            frameon=True,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_best_qualitative_result(
    output_path: Path,
    metodo_v: str = "hsv",
    dpi: int = 300,
    lang: str = "ptbr",
) -> Optional[Path]:
    """
    [EN] Figure 6 (300 DPI): Qualitative illustration of the best few-shot model
    (SAM 3.1, K=3, seed=42) on medium and high weed-infestation scenes, rendering
    SunPatiens crop (cyan-blue) and semantically excluded weeds (vivid red,
    ``V \\ M_crop``).

    Args:
        output_path: Destination PNG path.
        metodo_v: Vegetation-mask method ``V`` (default: ``"hsv"``).
        dpi: Export resolution in DPI (default: ``300``).
        lang: Output language (``"ptbr"`` or ``"en"``).

    Returns:
        ``output_path`` on success, or ``None`` if required images/masks are missing.

    [PT-BR] Figura 6 (300 DPI): Demonstração qualitativa do melhor resultado few-shot
    proposto (SAM 3.1 K=3), exibindo SunPatiens (azul-ciano) e plantas invasoras
    (vermelho-vivo por exclusão semântica ``V \\ M_cultura``), sem título interno.

    Parâmetros:
        output_path: Caminho PNG de saída.
        metodo_v: Método de máscara ``V`` (padrão: ``"hsv"``).
        dpi: Resolução em DPI (padrão: 300).
        lang: Idioma dos rótulos (``"ptbr"`` ou ``"en"``).

    Retorno:
        ``output_path`` em sucesso ou ``None`` se arquivos de entrada faltarem.
    """
    exp_dir = PROJECT_ROOT / "cache_predicoes" / "grupoA__sam31__few_shot_exemplar__K03__seed42" / "teste_30"
    img_dir = PROJECT_ROOT / "Sumpatiens_70_30" / "teste_30"
    if not exp_dir.is_dir() or not img_dir.is_dir():
        return None

    lkey = _normalize_lang(lang)
    scenes = (
        (
            "20260504_160832",
            "(a) Original — Infestação Média" if lkey == "ptbr" else "(a) Original — Medium Infestation",
            "(b) SAM 3.1 (K=3) + Exclusão HSV" if lkey == "ptbr" else "(b) SAM 3.1 (K=3) + HSV Exclusion",
        ),
        (
            "20260521_091259",
            "(c) Original — Infestação Alta" if lkey == "ptbr" else "(c) Original — High Infestation",
            "(d) SAM 3.1 (K=3) + Exclusão HSV" if lkey == "ptbr" else "(d) SAM 3.1 (K=3) + HSV Exclusion",
        ),
    )

    params_hsv, params_exg, morph_params = mve.carregar_parametros_calibrados()
    target_size = (1600, 900)
    rendered_panels: List[Tuple[np.ndarray, np.ndarray, str, str]] = []

    for image_id, tag_orig, tag_ov in scenes:
        img_p = img_dir / f"{image_id}.jpg"
        mask_p = exp_dir / f"{image_id}_mask.png"
        if not img_p.is_file() or not mask_p.is_file():
            return None

        img_bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        mask_gray = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
        if img_bgr is None or mask_gray is None:
            return None

        crop_bin_raw = (mask_gray > 0).astype(np.uint8) * 255
        res_exc = mve.executar_exclusao_em_imagem(
            img_bgr,
            crop_bin_raw,
            metodo_v=metodo_v,
            params_hsv=params_hsv,
            params_exg=params_exg,
            morph_params=morph_params,
        )
        crop_full = (res_exc.mascara_cultura_tratada > 0).astype(np.uint8) * 255
        weed_full = (res_exc.mascara_invasora > 0).astype(np.uint8) * 255

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if img_rgb.shape[0] > img_rgb.shape[1]:
            img_rgb = cv2.rotate(img_rgb, cv2.ROTATE_90_CLOCKWISE)
            crop_full = cv2.rotate(crop_full, cv2.ROTATE_90_CLOCKWISE)
            weed_full = cv2.rotate(weed_full, cv2.ROTATE_90_CLOCKWISE)

        img_small = cv2.resize(img_rgb, target_size, interpolation=cv2.INTER_AREA)
        crop_small = cv2.resize(crop_full, target_size, interpolation=cv2.INTER_NEAREST) > 0
        weed_small = cv2.resize(weed_full, target_size, interpolation=cv2.INTER_NEAREST) > 0

        overlay_f = img_small.astype(np.float32)
        crop_color = np.array([0.0, 145.0, 255.0], dtype=np.float32)
        weed_color = np.array([255.0, 35.0, 35.0], dtype=np.float32)
        overlay_f[crop_small] = overlay_f[crop_small] * 0.56 + crop_color * 0.44
        overlay_f[weed_small] = overlay_f[weed_small] * 0.35 + weed_color * 0.65
        overlay_u8 = np.clip(overlay_f, 0, 255).astype(np.uint8)

        contours_crop, _ = cv2.findContours(crop_small.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours_weed, _ = cv2.findContours(weed_small.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay_u8, contours_crop, -1, (0, 225, 255), 3)
        cv2.drawContours(overlay_u8, contours_weed, -1, (255, 210, 0), 3)

        rendered_panels.append((img_small, overlay_u8, tag_orig, tag_ov))

    configure_q1_matplotlib_style()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12.0, 7.2),
        dpi=dpi,
        gridspec_kw={"wspace": 0.04, "hspace": 0.05},
    )

    tag_bbox = dict(boxstyle="round,pad=0.25", facecolor="#111111", alpha=0.72, edgecolor="none")
    for row_idx, (img_s, ov_s, tag_orig, tag_ov) in enumerate(rendered_panels):
        ax_l = axes[row_idx, 0]
        ax_r = axes[row_idx, 1]
        ax_l.imshow(img_s)
        ax_r.imshow(ov_s)
        ax_l.text(0.015, 0.96, tag_orig, transform=ax_l.transAxes, va="top", ha="left", fontsize=9, fontweight="bold", color="white", bbox=tag_bbox)
        ax_r.text(0.015, 0.96, tag_ov, transform=ax_r.transAxes, va="top", ha="left", fontsize=9, fontweight="bold", color="white", bbox=tag_bbox)
        for ax in (ax_l, ax_r):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

    crop_leg = (
        "SunPatiens (Cultura — $M_{cultura}$)"
        if lkey == "ptbr"
        else "SunPatiens (Crop — $M_{crop}$)"
    )
    weed_leg = (
        "Plantas Invasoras / Ervas Daninhas (Exclusão — $V \\setminus M_{cultura}$)"
        if lkey == "ptbr"
        else "Weeds (Semantic Exclusion — $V \\setminus M_{crop}$)"
    )
    patches = [
        Patch(facecolor=(0.0, 145.0 / 255.0, 1.0, 0.78), edgecolor=(0.0, 225.0 / 255.0, 1.0), linewidth=1.6, label=crop_leg),
        Patch(facecolor=(1.0, 35.0 / 255.0, 35.0 / 255.0, 0.85), edgecolor=(1.0, 210.0 / 255.0, 0.0), linewidth=1.6, label=weed_leg),
    ]
    fig.legend(
        handles=patches,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        fontsize=9.5,
        frameon=True,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_fewshot_single_plant_exemplars(
    output_path: Path,
    dpi: int = 300,
    lang: str = "ptbr",
) -> Optional[Path]:
    """
    [EN] Figure 7 (300 DPI): Single-plant few-shot exemplar protocol (K=3, seed=42).
    Contrasts isolated training scenes used by supervised baselines (row 1) with
    neighbor-masked visual exemplar crops fed to SAM 3 / SAM 3.1 / YOLOE (row 2).

    Args:
        output_path: Destination PNG path.
        dpi: Export resolution in DPI (default: ``300``).
        lang: Output language (``"ptbr"`` or ``"en"``).

    Returns:
        ``output_path`` on success, or ``None`` if fewer than 3 assets are available.

    [PT-BR] Figura 7 (300 DPI): Protocolo few-shot de planta única (K=3, seed=42),
    confrontando cenas isoladas usadas nos baselines supervisionados (linha 1) e
    recortes contextuais de exemplar visual usados em SAM 3 / SAM 3.1 / YOLOE (linha 2).

    Parâmetros:
        output_path: Caminho PNG de saída.
        dpi: Resolução em DPI (padrão: 300).
        lang: Idioma dos rótulos (``"ptbr"`` ou ``"en"``).

    Retorno:
        ``output_path`` em sucesso ou ``None`` se houver menos de 3 exemplares.
    """
    import inferencia_sam31 as inf

    cfg = inf.load_experiment_config(DEFAULT_CONFIG_PATH)
    splits = inf.load_split_records(cfg)
    assets = inf.ensure_fewshot_seed_assets(cfg, splits, k=3, seed=42)
    if len(assets) < 3:
        return None

    lkey = _normalize_lang(lang)
    canvas_w, canvas_h = 680, 560

    iso_badges = (
        (
            "(a) Cena isolada — Baixa (K=3)",
            "(b) Cena isolada — Média (K=3)",
            "(c) Cena isolada — Alta (K=3)",
        )
        if lkey == "ptbr"
        else (
            "(a) Isolated Scene — Low (K=3)",
            "(b) Isolated Scene — Medium (K=3)",
            "(c) Isolated Scene — High (K=3)",
        )
    )
    crop_badges = (
        (
            "(d) Exemplar visual (+) — Baixa",
            "(e) Exemplar visual (+) — Média",
            "(f) Exemplar visual (+) — Alta",
        )
        if lkey == "ptbr"
        else (
            "(d) Visual Exemplar (+) — Low",
            "(e) Visual Exemplar (+) — Medium",
            "(f) Visual Exemplar (+) — High",
        )
    )

    iso_panels: List[Tuple[np.ndarray, str]] = []
    for asset, badge in zip(assets[:3], iso_badges):
        iso_bgr = cv2.imread(str(asset["cena_isolada_jpg"]), cv2.IMREAD_COLOR)
        if iso_bgr is None:
            return None
        iso_rgb = cv2.cvtColor(iso_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = iso_rgb.shape[:2]
        x1, y1, x2, y2 = inf._extract_single_bbox_from_json(asset["cena_isolada_json"])
        if orig_h > orig_w:
            iso_rgb = cv2.rotate(iso_rgb, cv2.ROTATE_90_CLOCKWISE)
            x1, y1, x2, y2 = (orig_h - y2, x1, orig_h - y1, x2)

        canvas, _, (ox, oy, _, _, scale) = _letterbox_rgb_and_mask(
            iso_rgb, mask=None, canvas_w=canvas_w, canvas_h=canvas_h
        )
        bx1 = max(0, min(canvas_w - 1, int(round(ox + x1 * scale))))
        by1 = max(0, min(canvas_h - 1, int(round(oy + y1 * scale))))
        bx2 = max(0, min(canvas_w - 1, int(round(ox + x2 * scale))))
        by2 = max(0, min(canvas_h - 1, int(round(oy + y2 * scale))))
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (0, 230, 118), 4)
        iso_panels.append((canvas, badge))

    crop_panels: List[Tuple[np.ndarray, str]] = []
    for asset, badge in zip(assets[:3], crop_badges):
        crop_bgr = cv2.imread(str(asset["planta_unica_jpg"]), cv2.IMREAD_COLOR)
        if crop_bgr is None:
            return None
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        canvas, _, (ox, oy, _, _, scale) = _letterbox_rgb_and_mask(
            crop_rgb, mask=None, canvas_w=canvas_w, canvas_h=canvas_h
        )
        x1, y1, x2, y2 = asset["crop_bbox_xyxy"]
        bx1 = max(0, min(canvas_w - 1, int(round(ox + x1 * scale))))
        by1 = max(0, min(canvas_h - 1, int(round(oy + y1 * scale))))
        bx2 = max(0, min(canvas_w - 1, int(round(ox + x2 * scale))))
        by2 = max(0, min(canvas_h - 1, int(round(oy + y2 * scale))))
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (0, 230, 118), 4)
        crop_panels.append((canvas, badge))

    configure_q1_matplotlib_style()
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(12.4, 7.0),
        dpi=dpi,
        gridspec_kw={"wspace": 0.04, "hspace": 0.06},
    )
    tag_bbox = dict(
        boxstyle="round,pad=0.22", facecolor="#111111", alpha=0.85, edgecolor="none"
    )
    for row_idx, panels in enumerate((iso_panels, crop_panels)):
        for col_idx, (canvas, badge) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(canvas)
            ax.text(
                0.018,
                0.985,
                badge,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=7.6,
                fontweight="bold",
                color="white",
                bbox=tag_bbox,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

    if lkey == "ptbr":
        pos_leg = "Planta única anotada (+): cultura SunPatiens"
        mask_leg = "Demais plantas SunPatiens mascaradas (cor mediana do substrato)"
    else:
        pos_leg = "Annotated single plant (+): SunPatiens crop"
        mask_leg = "Neighboring SunPatiens masked (median substrate color)"

    legend_handles = [
        Patch(
            facecolor="none",
            edgecolor=(0.0, 230.0 / 255.0, 118.0 / 255.0),
            linewidth=2.2,
            label=pos_leg,
        ),
        Patch(
            facecolor=(105.0 / 255.0, 89.0 / 255.0, 75.0 / 255.0),
            edgecolor="#444444",
            linewidth=1.5,
            label=mask_leg,
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        fontsize=8.8,
        frameon=True,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


# =============================================================================
# [EN] Manual Audit Aggregation & Figure 8 | [PT-BR] Auditoria Manual e Figura 8
# =============================================================================
def aggregate_error_decomposition(
    decomp_rows: Sequence[dict],
    oracle_v_rows: Sequence[dict],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """
    [EN] Aggregate results from the independent manual audit subset (n = 40):
      1. Oracle ``V`` validation summary by ``metodo_v`` and Group D stratum;
      2. Paired Wilcoxon + Holm-Bonferroni tests comparing ``V`` methods on ``eps_V``;
      3. Exact orthogonal error decomposition (``eps_total = eps_crop + eps_V - eps_inter``)
         and real weed metrics per model (Mean ± SD + stratified 95% bootstrap CI).

    Args:
        decomp_rows: Rows from ``decomposicao_erro.csv``.
        oracle_v_rows: Rows from ``validacao_v_auditoria_manual.csv``.
        n_boot: Bootstrap iterations (default: ``10000``).
        alpha: Significance level (default: ``0.05``).
        seed: Bootstrap RNG seed.

    Returns:
        Tuple ``(agg_decomp, oracle_summary, wilcoxon_v_rows)``.

    [PT-BR] Agrega os resultados da auditoria manual independente (n=40):
    1. Resumo por método V e estrato do oráculo (``G_inv^V`` vs ``G_inv^real``);
    2. Comparações pareadas de Wilcoxon + Holm-Bonferroni entre métodos V;
    3. Decomposição ortogonal do erro e métricas reais de invasoras por modelo
       (Média ± DP + IC 95% bootstrap).

    Parâmetros:
        decomp_rows: Linhas de ``decomposicao_erro.csv``.
        oracle_v_rows: Linhas de ``validacao_v_auditoria_manual.csv``.
        n_boot: Número de reamostragens bootstrap (padrão: 10.000).
        alpha: Nível de significância (padrão: 0.05).
        seed: Semente determinística do bootstrap.

    Retorno:
        Tupla ``(agg_decomp, oracle_summary, wilcoxon_v_rows)``.
    """
    oracle_metrics = (
        "area_real_pct",
        "area_v_inv_pct",
        "iou_v_real",
        "dice_v_real",
        "precisao_v_real",
        "recall_v_real",
        "eps_V",
        "eps_V_fp_artefato",
        "eps_V_fn_omitida",
    )
    oracle_summary: List[dict] = []
    oracle_by_v_cat: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    oracle_by_v_img: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for r in oracle_v_rows:
        mv = str(r.get("metodo_v", "")).strip()
        cat = str(r.get("categoria", "")).strip().lower()
        iid = str(r.get("image_id", "")).strip()
        oracle_by_v_cat[(mv, "global")].append(r)
        oracle_by_v_cat[(mv, cat)].append(r)
        if iid:
            oracle_by_v_img[mv][iid] = r

    for (mv, scope), sub_rows in sorted(oracle_by_v_cat.items()):
        out_o: Dict[str, Any] = {
            "metodo_v": mv,
            "categoria": scope,
            "n_imagens": len(sub_rows),
        }
        strata = [str(r.get("categoria", "")) for r in sub_rows]
        for mk in oracle_metrics:
            vals = [v for r in sub_rows if (v := _to_float(r.get(mk))) is not None]
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            ci_lo, ci_hi = stratified_bootstrap_ci(
                arr, strata=strata if scope == "global" else None, n_boot=n_boot, alpha=alpha, seed=seed
            )
            mean_v = float(np.mean(arr))
            dp_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            out_o[f"{mk}_media"] = round(mean_v, 6)
            out_o[f"{mk}_dp"] = round(dp_v, 6)
            out_o[f"{mk}_ic95_inf"] = round(ci_lo, 6)
            out_o[f"{mk}_ic95_sup"] = round(ci_hi, 6)
        oracle_summary.append(out_o)

    # Wilcoxon pareado entre métodos V sobre as mesmas n=40 imagens auditadas
    wilcoxon_v_rows: List[dict] = []
    v_methods = sorted(oracle_by_v_img.keys())
    v_test_metrics = ("eps_V", "eps_V_fp_artefato", "eps_V_fn_omitida", "dice_v_real", "iou_v_real", "precisao_v_real", "recall_v_real")
    if len(v_methods) >= 2:
        for mk in v_test_metrics:
            fam_rows: List[dict] = []
            for i in range(len(v_methods)):
                for j in range(i + 1, len(v_methods)):
                    va, vb = v_methods[i], v_methods[j]
                    common = sorted(set(oracle_by_v_img[va].keys()) & set(oracle_by_v_img[vb].keys()))
                    xa = [_to_float(oracle_by_v_img[va][iid].get(mk)) for iid in common]
                    yb = [_to_float(oracle_by_v_img[vb][iid].get(mk)) for iid in common]
                    pairs = [(a, b) for a, b in zip(xa, yb) if a is not None and b is not None]
                    if len(pairs) < 2:
                        continue
                    wres = compute_paired_wilcoxon_and_effects([p[0] for p in pairs], [p[1] for p in pairs])
                    fam_rows.append(
                        {
                            "metrica": mk,
                            "metodo_v_a": va,
                            "metodo_v_b": vb,
                            "n_pares": int(wres["n_pares"]),
                            "n_nao_nulos": int(wres["n_nao_nulos"]),
                            "media_a": round(float(wres["media_a"]), 6),
                            "media_b": round(float(wres["media_b"]), 6),
                            "diferenca_media": round(float(wres["diferenca_media"]), 6),
                            "diferenca_mediana": round(float(wres["diferenca_mediana"]), 6),
                            "p_bruto": float(wres["p_bruto"]),
                            "cohen_d_pareado": round(float(wres["cohen_d_pareado"]), 6),
                            "rank_biserial_r": round(float(wres["rank_biserial_r"]), 6),
                        }
                    )
            if fam_rows:
                adj_p = holm_bonferroni_adjust([r["p_bruto"] for r in fam_rows])
                for r, pa in zip(fam_rows, adj_p):
                    r["p_bruto"] = round(float(r["p_bruto"]), 8)
                    r["p_holm"] = round(float(pa), 8)
                    r["significativo_holm"] = bool(pa < alpha)
                wilcoxon_v_rows.extend(fam_rows)

    # Agregação por modelo + sementes para decomposição de erro
    decomp_metrics = (
        "eps_total",
        "eps_cultura",
        "eps_V",
        "eps_inter",
        "frac_erro_atribuivel_cultura",
        "frac_erro_atribuivel_V",
        "eps_cultura_fn_vazamento",
        "eps_cultura_fp_absorcao",
        "eps_V_fp_artefato",
        "eps_V_fn_omitida",
        "iou_invasora_real",
        "dice_invasora_real",
        "precisao_invasora_real",
        "recall_invasora_real",
        "area_invasora_real_pct",
        "area_invasora_pred_pct",
        "erro_area_invasora_real_pct",
    )
    boot_metrics = {"eps_total", "eps_cultura", "eps_V", "dice_invasora_real", "recall_invasora_real"}

    grouped: Dict[Tuple[str, ...], List[dict]] = defaultdict(list)
    for r in decomp_rows:
        grouped[config_group_key(r, include_k=True, include_v=True)].append(r)

    agg_decomp: List[dict] = []
    for gk in sorted(grouped.keys()):
        rows_cfg = grouped[gk]
        rep = rows_cfg[0]
        for scope in ("global", *CATEGORIES):
            sub_rows = rows_cfg if scope == "global" else [r for r in rows_cfg if str(r.get("categoria", "")).lower() == scope]
            if not sub_rows:
                continue
            by_seed: Dict[str, List[dict]] = defaultdict(list)
            by_img: Dict[str, List[dict]] = defaultdict(list)
            for r in sub_rows:
                by_seed[str(r.get("seed", "")).strip()].append(r)
                by_img[str(r.get("image_id", "")).strip()].append(r)

            out_d: Dict[str, Any] = {
                "grupo": rep.get("grupo", ""),
                "modelo": rep.get("modelo", ""),
                "variante": rep.get("variante", ""),
                "regime": rep.get("regime", ""),
                "k": _to_k_str(rep.get("k")),
                "prompt": rep.get("prompt", ""),
                "metodo_v": rep.get("metodo_v", ""),
                "categoria": scope,
                "rotulo": config_display_label(rep),
                "n_sementes": len(by_seed),
                "n_imagens": len(by_img),
            }
            id_errs = [v for r in sub_rows if (v := _to_float(r.get("erro_identidade_decomp"))) is not None]
            out_d["max_erro_identidade_decomp"] = max(id_errs) if id_errs else 0.0

            for mk in decomp_metrics:
                seed_means = []
                for s_rows in by_seed.values():
                    vs = [v for r in s_rows if (v := _to_float(r.get(mk))) is not None]
                    if vs:
                        seed_means.append(float(np.mean(vs)))
                if seed_means:
                    s_arr = np.asarray(seed_means, dtype=np.float64)
                    s_m = float(np.mean(s_arr))
                    s_sd = float(np.std(s_arr, ddof=1)) if s_arr.size > 1 else 0.0
                    out_d[f"{mk}_media"] = round(s_m, 6)
                    out_d[f"{mk}_dp"] = round(s_sd, 6)
                    out_d[f"{mk}_media_dp"] = f"{s_m:.4f} ± {s_sd:.4f}"
                else:
                    out_d[f"{mk}_media"] = ""
                    out_d[f"{mk}_dp"] = ""
                    out_d[f"{mk}_media_dp"] = ""

                if mk in boot_metrics and by_img:
                    img_vals = []
                    img_cats = []
                    for iid in sorted(by_img.keys()):
                        vs = [v for r in by_img[iid] if (v := _to_float(r.get(mk))) is not None]
                        if vs:
                            img_vals.append(float(np.mean(vs)))
                            img_cats.append(str(by_img[iid][0].get("categoria", "")))
                    if img_vals:
                        ci_lo, ci_hi = stratified_bootstrap_ci(
                            img_vals,
                            strata=img_cats if scope == "global" else None,
                            n_boot=n_boot,
                            alpha=alpha,
                            seed=seed,
                        )
                        out_d[f"{mk}_ic95_inf"] = round(ci_lo, 6)
                        out_d[f"{mk}_ic95_sup"] = round(ci_hi, 6)

            agg_decomp.append(out_d)

    return agg_decomp, oracle_summary, wilcoxon_v_rows


def plot_manual_audit_decomposition(
    agg_decomp_rows: Sequence[dict],
    oracle_summary_rows: Sequence[dict],
    output_path: Path,
    metodo_v: str = "hsv",
    dpi: int = 300,
    lang: str = "ptbr",
) -> Optional[Path]:
    """
    [EN] Figure 8 (300 DPI): Exact orthogonal error decomposition on the manually
    audited subset (n = 40).
      - Panel (a): Crop segmenter error (``eps_crop``), chromatic mask error
        (``eps_V``), and net total error (``eps_total``) for key models under ``V = HSV``.
      - Panel (b): Oracle validation of ``V`` (HSV, ExG, SAM 3.1 text) vs. ``G_real``
        across strata, decomposing substrate/moss FP vs. missed-weed FN.

    Args:
        agg_decomp_rows: Aggregated decomposition rows.
        oracle_summary_rows: Oracle ``V`` summary rows.
        output_path: Destination PNG path.
        metodo_v: Vegetation-mask method for Panel (a) (default: ``"hsv"``).
        dpi: Export resolution in DPI (default: ``300``).
        lang: Output language (``"ptbr"`` or ``"en"``).

    Returns:
        ``output_path`` on success, or ``None`` if input tables are empty.

    [PT-BR] Figura 8 (300 DPI): Decomposição formal do erro na auditoria manual
    independente (n=40).
    Painel (a): Erro da cultura (``eps_cultura``), erro do filtro V (``eps_V``) e
                erro líquido total (``eps_total``) para arquiteturas representativas.
    Painel (b): Validação oráculo das máscaras de vegetação (HSV, ExG e SAM 3.1 texto)
                contra anotações humanas (``G_real``), decompondo FP vs FN por estrato.

    Parâmetros:
        agg_decomp_rows: Linhas agregadas da decomposição de erro.
        oracle_summary_rows: Linhas resumidas da validação oráculo de ``V``.
        output_path: Caminho PNG de saída.
        metodo_v: Método de máscara ``V`` no Painel (a) (padrão: ``"hsv"``).
        dpi: Resolução em DPI (padrão: 300).
        lang: Idioma dos rótulos (``"ptbr"`` ou ``"en"``).

    Retorno:
        ``output_path`` em sucesso ou ``None`` se tabelas estiverem vazias.
    """
    if not agg_decomp_rows or not oracle_summary_rows:
        return None

    lkey = _normalize_lang(lang)
    configure_q1_matplotlib_style()

    model_specs = [
        ("sam31", "zero_shot_texto", "", "sunpatiens plant", "SAM 3.1 Zero-Shot (T)"),
        ("sam31", "few_shot_exemplar", "1", "", "SAM 3.1 Few-Shot K=1"),
        ("sam31", "few_shot_exemplar", "3", "", "SAM 3.1 Few-Shot K=3"),
        ("sam31", "texto_mais_exemplar", "10", "sunpatiens plant", "SAM 3.1 T+I K=10"),
        ("yolo11s-seg", "few_shot", "1", "", "YOLO11s-seg FS K=1"),
        ("yolo11s-seg", "few_shot", "20", "", "YOLO11s-seg FS K=20"),
        ("yolo11s-seg", "full_supervision", "", "", "YOLO11s-seg Full (n=92)" if lkey == "en" else "YOLO11s-seg Full (n=92)"),
        ("unet_resnet34", "full_supervision", "", "", "U-Net (R34) Full (n=92)"),
    ]

    lookup: Dict[Tuple[str, str, str, str], dict] = {}
    for r in agg_decomp_rows:
        if str(r.get("metodo_v", "")).strip() != metodo_v or str(r.get("categoria", "")).lower() != "global":
            continue
        k_val = _to_k_str(r.get("k"))
        pr = str(r.get("prompt", "")).strip()
        lookup[(str(r.get("modelo", "")).strip(), str(r.get("regime", "")).strip(), k_val, pr)] = r

    panel_a_items: List[dict] = []
    for mod, reg, k_s, pr, lbl in model_specs:
        row = lookup.get((mod, reg, k_s, pr))
        if row is None:
            continue
        ec = (_to_float(row.get("eps_cultura_media")) or 0.0) * 100.0
        ev = (_to_float(row.get("eps_V_media")) or 0.0) * 100.0
        et = (_to_float(row.get("eps_total_media")) or 0.0) * 100.0
        fv = (_to_float(row.get("frac_erro_atribuivel_V_media")) or 0.0) * 100.0
        panel_a_items.append({"label": lbl, "ec": ec, "ev": ev, "et": et, "fv": fv})

    if not panel_a_items:
        return None

    oracle_lookup: Dict[Tuple[str, str], dict] = {
        (str(r.get("metodo_v", "")).strip(), str(r.get("categoria", "")).strip().lower()): r
        for r in oracle_summary_rows
    }

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=dpi, gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.28})

    # --- Painel (a): Barras horizontais comparando eps_cultura, eps_V e eps_total ---
    ys = np.arange(len(panel_a_items))[::-1]
    bar_h = 0.34
    ecs = [it["ec"] for it in panel_a_items]
    evs = [it["ev"] for it in panel_a_items]
    ets = [it["et"] for it in panel_a_items]
    fvs = [it["fv"] for it in panel_a_items]
    ylabels_a = [it["label"] for it in panel_a_items]

    lbl_ec = "Erro do segmentador da cultura ($\\varepsilon_{\\mathrm{cultura}}$)" if lkey == "ptbr" else "Crop segmenter error ($\\varepsilon_{\\mathrm{crop}}$)"
    lbl_ev = "Erro da máscara cromática $V_{\\mathrm{HSV}}$ ($\\varepsilon_V$)" if lkey == "ptbr" else "Chromatic mask $V_{\\mathrm{HSV}}$ error ($\\varepsilon_V$)"
    lbl_et = "Erro líquido total ($\\varepsilon_{\\mathrm{total}} = \\varepsilon_{\\mathrm{cult}} + \\varepsilon_V - \\varepsilon_{\\mathrm{inter}}$)" if lkey == "ptbr" else "Net total error ($\\varepsilon_{\\mathrm{total}} = \\varepsilon_{\\mathrm{crop}} + \\varepsilon_V - \\varepsilon_{\\mathrm{inter}}$)"

    ax_a.barh(ys + 0.18, ecs, height=bar_h, color="#0072B2", alpha=0.90, label=lbl_ec)
    ax_a.barh(ys - 0.18, evs, height=bar_h, color="#E69F00", alpha=0.90, label=lbl_ev)
    ax_a.scatter(ets, ys, marker="D", s=44, color="#111111", zorder=5, label=lbl_et)

    max_x_a = max(max(ecs), max(evs), max(ets))
    for y_pos, ec, ev, et, fv in zip(ys, ecs, evs, ets, fvs):
        x_txt = max(ec, ev, et) + 0.36
        txt_s = f"{et:.2f}% ({fv:.0f}% V)".replace(".", ",") if lkey == "ptbr" else f"{et:.2f}% ({fv:.0f}% V)"
        ax_a.text(x_txt, y_pos, txt_s, va="center", ha="left", fontsize=7.8, color="#222222")

    ax_a.set_yticks(ys)
    ax_a.set_yticklabels(ylabels_a, fontsize=8.5)
    ax_a.set_xlim(0.0, max_x_a * 1.40)
    ax_a.set_xlabel("Fração de Pixels da Imagem (%)" if lkey == "ptbr" else "Image Pixel Fraction (%)")
    ax_a.text(
        0.01,
        1.03,
        "(a) Decomposição do erro sob $V_{\\mathrm{HSV}}$ ($n=40$)" if lkey == "ptbr" else "(a) Error Decomposition under $V_{\\mathrm{HSV}}$ ($n=40$)",
        transform=ax_a.transAxes,
        fontsize=9.5,
        fontweight="bold",
        color="#222222",
    )
    ax_a.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1, fontsize=7.8, frameon=True)

    # --- Painel (b): Oráculo V_HSV vs V_ExG vs V_SAM31 (FP vs FN por estrato) ---
    strata_order = ("global", "baixa", "media", "alta")
    strata_labels = (
        ["Global\n(n=40)", "Baixa\n(n=14)", "Média\n(n=13)", "Alta\n(n=13)"]
        if lkey == "ptbr"
        else ["Global\n(n=40)", "Low\n(n=14)", "Medium\n(n=13)", "High\n(n=13)"]
    )
    v_specs = [
        ("hsv", "HSV", "#D55E00", "#56B4E9"),
        ("exg", "ExG", "#009E73", "#88CCEE"),
        ("sam31_texto", "SAM 3.1 (T)", "#CC79A7", "#332288"),
    ]
    x_grp = np.arange(len(strata_order))
    width_b = 0.27
    offsets = [-width_b, 0.0, width_b]

    global_dices = {}
    for mv, lbl_m, _, _ in v_specs:
        r_g = oracle_lookup.get((mv, "global"), {})
        gd = _to_float(r_g.get("dice_v_real_media")) or 0.0
        global_dices[mv] = gd

    max_y_b = 0.0
    for (mv, lbl_m, col_fp, col_fn), off in zip(v_specs, offsets):
        fps = [(_to_float(oracle_lookup.get((mv, sc), {}).get("eps_V_fp_artefato_media")) or 0.0) * 100.0 for sc in strata_order]
        fns = [(_to_float(oracle_lookup.get((mv, sc), {}).get("eps_V_fn_omitida_media")) or 0.0) * 100.0 for sc in strata_order]
        tots = [fp + fn for fp, fn in zip(fps, fns)]
        max_y_b = max(max_y_b, max(tots))

        dice_txt = f"{global_dices[mv]:.3f}".replace(".", ",") if lkey == "ptbr" else f"{global_dices[mv]:.3f}"
        lbl_fp = f"{lbl_m} — FP (substr./musgo) | Dice={dice_txt}" if lkey == "ptbr" else f"{lbl_m} — FP (substrate/moss) | Dice={dice_txt}"
        lbl_fn = f"{lbl_m} — FN (invasora omitida)" if lkey == "ptbr" else f"{lbl_m} — FN (missed weed)"

        ax_b.bar(x_grp + off, fps, width=width_b * 0.88, color=col_fp, alpha=0.90, label=lbl_fp)
        ax_b.bar(x_grp + off, fns, width=width_b * 0.88, bottom=fps, color=col_fn, alpha=0.90, hatch="///", edgecolor="#222222", linewidth=0.4, label=lbl_fn)

        for xi, tot in zip(x_grp + off, tots):
            val_txt = f"{tot:.2f}%".replace(".", ",") if lkey == "ptbr" else f"{tot:.2f}%"
            ax_b.text(xi, tot + 0.10, val_txt, ha="center", va="bottom", fontsize=6.5, rotation=28, color="#222222")

    ax_b.set_xticks(x_grp)
    ax_b.set_xticklabels(strata_labels, fontsize=8.5)
    ax_b.set_ylim(0.0, max_y_b * 1.28)
    ax_b.set_ylabel("Erro Intrínseco da Máscara $\\varepsilon_V$ (% da imagem)" if lkey == "ptbr" else "Intrinsic Mask Error $\\varepsilon_V$ (% of image)")
    ax_b.text(
        0.01,
        1.03,
        "(b) Validação oráculo de $V$ vs. $G_{\\mathrm{inv}}^{\\mathrm{real}}$ (FP + FN)" if lkey == "ptbr" else "(b) Oracle $V$ vs. $G_{\\mathrm{inv}}^{\\mathrm{real}}$ Validation (FP + FN)",
        transform=ax_b.transAxes,
        fontsize=9.5,
        fontweight="bold",
        color="#222222",
    )
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, -0.15), ncol=1, fontsize=7.3, frameon=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


# =============================================================================
# [EN] CLI & Main Execution Entry Point | [PT-BR] CLI e Ponto de Entrada Principal
# =============================================================================
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """
    [EN] Parse CLI arguments for statistical aggregation and Q1 figure generation.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Populated ``argparse.Namespace``.

    [PT-BR] Analisa argumentos CLI para estatística inferencial e geração de figuras.

    Parâmetros:
        argv: Lista opcional de argumentos (padrão: ``sys.argv[1:]``).

    Retorno:
        Objeto ``argparse.Namespace`` preenchido.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Consolidação estatística (Média±DP, Bootstrap B=10.000, Wilcoxon + "
            "Holm-Bonferroni, Cohen d e rank-biserial) e figuras 300 DPI."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Caminho relativo para config_experimento.yaml.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Diretório contendo os CSVs gerados por avaliacao_metricas.py (padrão: outputs/).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Diretório de saída das figuras 300 DPI (padrão: outputs/figuras/).",
    )
    parser.add_argument(
        "--metodo-v",
        default="hsv",
        help="Método de máscara V utilizado nas figuras principais (padrão: hsv).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=None,
        help="Número de reamostragens bootstrap (padrão: 10000 do YAML).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Nível de significância alfa (padrão: 0.05 do YAML).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=None,
        help="Resolução das figuras em DPI (padrão: 300 do YAML).",
    )
    parser.add_argument(
        "--compare-all-pairs",
        action="store_true",
        help="Executa todos os pares possíveis de modelos além dos pares focais.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    [EN] CLI entry point orchestrating cross-seed aggregation, stratified bootstrap
    CIs (``B = 10,000``), paired Wilcoxon + Holm-Bonferroni tests, manual audit
    aggregation, and generation of bilingual Figures 1–8 at 300 DPI.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Exit status code (``0`` on success, ``1`` if required metric CSVs are missing).

    [PT-BR] Ponto de entrada principal de estatística e figuras: executa agregação
    entre sementes, bootstrap estratificado (B=10.000), Wilcoxon + Holm-Bonferroni,
    auditoria manual e geração das Figuras 1–8 (300 DPI) em PT-BR e EN.

    Parâmetros:
        argv: Lista opcional de argumentos CLI.

    Retorno:
        Código de saída (``0`` em sucesso, ``1`` se CSVs de métricas faltarem).
    """
    args = parse_args(argv)
    config_path = resolve_project_path(args.config)
    config = mve.carregar_config_experimento(config_path)
    caminhos = config.get("caminhos", {})
    eval_cfg = config.get("avaliacao_estatistica", {})

    results_dir = (
        resolve_project_path(args.results_dir)
        if args.results_dir is not None
        else resolve_project_path(caminhos.get("resultados_dir", "outputs"))
    )
    figures_dir = (
        resolve_project_path(args.figures_dir)
        if args.figures_dir is not None
        else resolve_project_path(caminhos.get("figuras_dir", "outputs/figuras"))
    )
    n_boot = int(args.n_boot) if args.n_boot is not None else int(eval_cfg.get("bootstrap_iteracoes", 10000))
    alpha = float(args.alpha) if args.alpha is not None else float(eval_cfg.get("nivel_significancia_alpha", 0.05))
    dpi = int(args.dpi) if args.dpi is not None else int(eval_cfg.get("dpi_figuras", 300))

    per_exp = read_csv_dicts(results_dir / "metricas_por_experimento.csv")
    per_img = read_csv_dicts(results_dir / "metricas_por_imagem.csv")
    group_d = read_csv_dicts(results_dir / "metricas_grupo_d_por_categoria.csv")
    f1_iou = read_csv_dicts(results_dir / "curva_f1_iou.csv")
    tradeoff = read_csv_dicts(results_dir / "curva_tradeoff_confianca.csv")
    decomp_rows = read_csv_dicts(results_dir / "decomposicao_erro.csv")
    oracle_v_rows = read_csv_dicts(results_dir / "validacao_v_auditoria_manual.csv")

    if not per_exp or not per_img:
        print(
            f"CSVs de métricas ausentes em '{format_portable_path(results_dir)}'. "
            "Execute 'python fontes/avaliacao_metricas.py' primeiro."
        )
        return 1

    stats_dir = results_dir / "estatisticas"
    stats_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Agregação entre sementes + IC 95% bootstrap (global e Grupo D)
    agg_global = aggregate_across_seeds(per_exp, per_img, n_boot=n_boot, alpha=alpha, seed=42)
    write_csv_dicts(agg_global, stats_dir / "agregacao_sementes.csv")

    agg_group_d: List[dict] = []
    if group_d:
        for cat in CATEGORIES:
            gd_cat = [r for r in group_d if str(r.get("categoria", "")).lower() == cat]
            img_cat = [r for r in per_img if str(r.get("categoria", "")).lower() == cat]
            if gd_cat and img_cat:
                agg_group_d.extend(
                    aggregate_across_seeds(gd_cat, img_cat, n_boot=n_boot, alpha=alpha, seed=42)
                )
        if agg_group_d:
            write_csv_dicts(agg_group_d, stats_dir / "agregacao_grupo_d_estatisticas.csv")

    # 2. Wilcoxon pareado + Holm-Bonferroni + Cohen d + rank-biserial
    pairwise_rows = run_pairwise_statistical_tests(
        per_img_rows=per_img,
        alpha=alpha,
        compare_all_pairs=args.compare_all_pairs,
    )
    if pairwise_rows:
        write_csv_dicts(pairwise_rows, stats_dir / "comparacoes_pareadas_wilcoxon.csv")

    # 2b. Auditoria manual (decomposição formal do erro + oráculo V)
    agg_decomp: List[dict] = []
    oracle_summary: List[dict] = []
    wilcoxon_v_rows: List[dict] = []
    if decomp_rows and oracle_v_rows:
        agg_decomp, oracle_summary, wilcoxon_v_rows = aggregate_error_decomposition(
            decomp_rows=decomp_rows,
            oracle_v_rows=oracle_v_rows,
            n_boot=n_boot,
            alpha=alpha,
            seed=42,
        )
        if agg_decomp:
            write_csv_dicts(agg_decomp, stats_dir / "agregacao_decomposicao_erro.csv")
        if oracle_summary:
            write_csv_dicts(oracle_summary, stats_dir / "resumo_validacao_v_auditoria.csv")
        if wilcoxon_v_rows:
            write_csv_dicts(wilcoxon_v_rows, stats_dir / "wilcoxon_auditoria_v.csv")

    # 3. Figuras Q1 (300 DPI) em PT-BR e EN (sem título interno nas imagens)
    fig_paths: Dict[str, Optional[str]] = {}
    fig_paths_ptbr: Dict[str, Optional[str]] = {}
    fig_paths_en: Dict[str, Optional[str]] = {}

    figure_specs = (
        ("fig1_curvas_aprendizado", "fig1_curvas_aprendizado_K.png"),
        ("fig2_sensibilidade_iou", "fig2_sensibilidade_iou.png"),
        ("fig3_tradeoff_confianca", "fig3_tradeoff_recall_precisao_invasora.png"),
        ("fig4_pareto_acuracia_latencia", "fig4_pareto_acuracia_latencia.png"),
        ("fig5_grupo_d_estratos", "fig5_grupo_d_estratos.png"),
        ("fig6_qualitativo_melhor_resultado", "fig6_qualitativo_melhor_resultado.png"),
        ("fig7_exemplares_fewshot", "fig7_exemplares_fewshot_planta_unica.png"),
        ("fig8_auditoria_manual", "fig8_auditoria_manual_decomposicao.png"),
    )

    for lang_code, lang_map in (("ptbr", fig_paths_ptbr), ("en", fig_paths_en)):
        lang_dir = figures_dir / lang_code
        p1 = plot_learning_curves(
            agg_global, lang_dir / figure_specs[0][1], metodo_v=args.metodo_v, dpi=dpi, lang=lang_code
        )
        p2 = plot_iou_sensitivity_curve(
            f1_iou, lang_dir / figure_specs[1][1], escopo="global", dpi=dpi, lang=lang_code
        )
        p3 = plot_recall_precision_tradeoff(
            tradeoff, per_exp, lang_dir / figure_specs[2][1], metodo_v=args.metodo_v, dpi=dpi, lang=lang_code
        )
        p4 = plot_accuracy_latency_pareto(
            agg_global, lang_dir / figure_specs[3][1], metodo_v=args.metodo_v, dpi=dpi, lang=lang_code
        )
        p5 = plot_group_d_strata(
            agg_group_d, lang_dir / figure_specs[4][1], metodo_v=args.metodo_v, dpi=dpi, lang=lang_code
        )
        p6 = plot_best_qualitative_result(
            lang_dir / figure_specs[5][1], metodo_v=args.metodo_v, dpi=dpi, lang=lang_code
        )
        p7 = plot_fewshot_single_plant_exemplars(
            lang_dir / figure_specs[6][1], dpi=dpi, lang=lang_code
        )
        p8 = plot_manual_audit_decomposition(
            agg_decomp, oracle_summary, lang_dir / figure_specs[7][1], metodo_v=args.metodo_v, dpi=dpi, lang=lang_code
        )
        for (fkey, _), p_out in zip(figure_specs, (p1, p2, p3, p4, p5, p6, p7, p8)):
            lang_map[fkey] = format_portable_path(p_out) if p_out else None

    # Espelho de compatibilidade na raiz de outputs/figuras/ usando a versão PT-BR sem título
    for fkey, fname in figure_specs:
        src = figures_dir / "ptbr" / fname
        dst = figures_dir / fname
        if src.is_file():
            shutil.copy2(src, dst)
            fig_paths[fkey] = format_portable_path(dst)
        else:
            fig_paths[fkey] = None

    resumo = {
        "gerado_em_utc": datetime.now(timezone.utc).isoformat(),
        "bootstrap_iteracoes": n_boot,
        "nivel_significancia_alpha": alpha,
        "correcao_multiplas_comparacoes": "holm-bonferroni",
        "dpi_figuras": dpi,
        "metodo_v_figuras": args.metodo_v,
        "n_configuracoes_agregadas": len(agg_global),
        "n_comparacoes_pareadas": len(pairwise_rows),
        "figuras_geradas": fig_paths,
        "figuras_geradas_ptbr": fig_paths_ptbr,
        "figuras_geradas_en": fig_paths_en,
    }
    with (stats_dir / "resumo_estatistico.json").open("w", encoding="utf-8") as handle:
        json.dump(resumo, handle, indent=2, ensure_ascii=False)

    print(
        f"Estatística e figuras ({dpi} DPI) concluídas: {len(agg_global)} configurações, "
        f"{len(pairwise_rows)} comparações pareadas -> {format_portable_path(stats_dir)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
