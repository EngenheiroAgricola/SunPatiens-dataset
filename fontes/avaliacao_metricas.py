#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[EN] Quantitative Evaluation of Crop Segmentation and Semantic Weed Exclusion.

Computes all pixel-level, instance-level, boundary-level, and operational weed
exclusion metrics for single-class crop segmentation (``sunpatiens``) and
label-free weed detection via semantic exclusion (``M_weed = V \\ M_crop``) over
``Sumpatiens_70_30/teste_30`` (n = 46 images) and the Group D infestation-tier
strata in ``teste_30_por_categoria/{baixa,media,alta}``.

Manuscript Section & Equation Mapping:
- Crop segmentation metrics (pixel IoU, binary mIoU, Dice/F1, Precision, Recall
  as primary phytotoxicity-protection metric; instance AP50/AP75/AP50:95 with
  101-point COCO interpolation; Boundary F-score at configurable tolerance,
  default 5 px; plant-count MAE/RMSE/bias/MAPE).
- Semantic weed exclusion & crop-to-weed leakage rate:
    ``L_{c->w} = |(V \\setminus M_crop^{pred}) ∩ (V ∩ G_crop)| / |V ∩ G_crop|``
  measuring the fraction of true green crop pixels erroneously routed to the
  weed spray mask (herbicide phytotoxicity risk).
- Surrogate weed metrics between ``P_weed^V = V \\ M_crop^{pred}`` and
  ``G_weed^V = V \\ G_crop``, plus absolute/signed/relative weed area error and
  confidence-threshold trade-off curves (``Recall_crop x Precision_weed``).
- Exact orthogonal error decomposition (Equation 11) on the manually audited
  stratified subset (n = 30–50 images, default 40) against independent human
  weed masks ``G_real``:
    ``eps_total = eps_crop + eps_V - eps_inter``
  with directional breakdown into crop FN leakage, crop FP absorption, V FP
  substrate/moss artifacts, and V FN omitted weeds.
- Oracle validation of vegetation masks ``V`` (HSV, ExG, HSV&ExG, HSV|ExG,
  SAM 3.1 text) against ``G_real`` prior to downstream statistical testing.

Inputs:
- ``fontes/config_experimento.yaml`` (experiment configuration & paths)
- ``Sumpatiens_70_30/manifest_split_70_30.csv`` (70/30 stratified split manifest)
- ``cache_predicoes/<experimento_id>/<split>/`` (predicted binary masks, RLE
  instance JSONs, optional probability maps, and ``resumo_execucao.json``)
- Optional ``outputs/auditoria_manual/mascaras_manuais_real/<image_id>_weed_real.png``

Outputs (written to ``--output-dir``, default ``outputs/``):
- ``metricas_por_imagem.csv``
- ``metricas_por_experimento.csv``
- ``metricas_grupo_d_por_categoria.csv``
- ``curva_f1_iou.csv``
- ``curva_tradeoff_confianca.csv``
- ``decomposicao_erro.csv`` (when audit masks or ``--proxy-auditoria-v`` exist)
- ``validacao_v_auditoria_manual.csv`` (when ``--somente-decomposicao`` is used)
- ``resumo_avaliacao.json``

CLI Examples:
    python fontes/avaliacao_metricas.py --split teste_30 --metodos-v hsv exg
    python fontes/avaliacao_metricas.py --preparar-auditoria --n-auditoria 40
    python fontes/avaliacao_metricas.py --somente-decomposicao \\
        --metodos-v hsv exg sam31_texto \\
        --audit-masks-dir outputs/auditoria_manual/mascaras_manuais_real

-------------------------------------------------------------------------------
[PT-BR] Avaliação Quantitativa de Segmentação da Cultura e Exclusão Semântica de Invasoras.

Calcula todas as métricas de desempenho para a segmentação de classe única
(``sunpatiens``) e para a detecção operacional de plantas invasoras via exclusão
semântica (``M_invasora = V - M_cultura``) sobre ``Sumpatiens_70_30/teste_30``
(46 imagens) e os estratos do Grupo D em ``teste_30_por_categoria/{baixa,media,alta}``.

Mapeamento com Seções e Equações do Manuscrito:
- Segmentação da cultura (pixel: mIoU binário, IoU, Dice/F1, Precisão e Recall
  como métrica prioritária de proteção contra fitotoxicidade; instância: AP50,
  AP75, AP50:95 com interpolação COCO de 101 pontos, Precisão/Recall/F1 de 0.50
  a 0.95 passo 0.05 e MAE/RMSE/viés/MAPE de contagem; contorno: Boundary F-score
  com tolerância configurável, padrão 5 px).
- Exclusão semântica e taxa de vazamento cultura->invasora:
    ``L_{c->w} = |(V \\ M_cultura^{prev}) ∩ (V ∩ G_cultura)| / |V ∩ G_cultura|``
  quantificando a fração de pixels verdes reais da cultura roteados erroneamente
  para a máscara de pulverização de invasoras.
- Métricas substitutas de invasoras entre ``(V - M_cultura_prevista)`` e
  ``(V - M_cultura_gold)``, erro absoluto/assinado/relativo de área invasora e
  curva de trade-off ``Recall_cultura x Precisão_invasora`` por limiar de confiança.
- Decomposição formal ortogonal do erro (Equação 11) em subconjunto estratificado
  verificado manualmente (30 a 50 imagens, padrão 40) contra máscaras humanas
  reais ``G_real``:
    ``eps_total = eps_cultura + eps_V - eps_inter``
  com decomposição direcional em vazamento FN da cultura, absorção FP, artefatos
  FP de V (substrato/musgo) e invasoras omitidas FN de V.
- Validação oráculo das máscaras de vegetação ``V`` (HSV, ExG, HSV&ExG, HSV|ExG,
  SAM 3.1 texto) contra ``G_real``.

Entradas e Saídas:
- Todos os caminhos padrão são estritamente relativos à raiz do repositório.
- Consome ``config_experimento.yaml``, ``manifest_split_70_30.csv`` e
  ``cache_predicoes/``; exporta CSVs UTF-8 BOM e ``resumo_avaliacao.json``.

Exemplos de CLI:
    python fontes/avaliacao_metricas.py --split teste_30 --metodos-v hsv exg
    python fontes/avaliacao_metricas.py --preparar-auditoria --n-auditoria 40
    python fontes/avaliacao_metricas.py --somente-decomposicao \\
        --metodos-v hsv exg sam31_texto \\
        --audit-masks-dir outputs/auditoria_manual/mascaras_manuais_real

Metadata / Metadados:
- Authors / Autores: <PREENCHER AUTORES>
- Repository DOI: <DEFINIR DOI>
- Dataverse DOI: <DEFINIR DATAVERSE DOI>
- License / Licença: MIT (Code)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# =============================================================================
# [EN] Project Paths & Experiment Constants | [PT-BR] Caminhos e Constantes
# =============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent  # [EN] Repository root directory | [PT-BR] Raiz do repositório
FONTES_DIR: Path = Path(__file__).resolve().parent           # [EN] Source scripts directory | [PT-BR] Diretório de scripts fonte
if str(FONTES_DIR) not in sys.path:
    sys.path.insert(0, str(FONTES_DIR))

import conversao_formatos as cf
import mascara_vegetacao_exclusao as mve


# [EN] Default YAML config, COCO IoU grid [0.50..0.95 step 0.05], confidence sweep grid, and Group D strata
# [PT-BR] YAML padrão, grade IoU COCO [0.50..0.95 passo 0.05], grade de confiança e estratos do Grupo D
DEFAULT_CONFIG_PATH: Path = FONTES_DIR / "config_experimento.yaml"
DEFAULT_IOU_THRESHOLDS: Tuple[float, ...] = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
DEFAULT_CONF_SWEEP: Tuple[float, ...] = (
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90
)
CATEGORIES: Tuple[str, ...] = ("baixa", "media", "alta")


# =============================================================================
# [EN] Path, Config & Bit-Packing Utilities | [PT-BR] Utilitários de Caminho, Config e Bits
# =============================================================================
def format_portable_path(path: Path, base_dir: Path = PROJECT_ROOT) -> str:
    """
    [EN] Return a portable POSIX path relative to the repository root.
    Ensures CSV/JSON outputs remain reproducible across Windows and Linux hosts.

    Args:
        path: Absolute or relative filesystem path to normalize.
        base_dir: Reference base directory (defaults to ``PROJECT_ROOT``).

    Returns:
        Relative POSIX path string (or filename if on a different drive).

    [PT-BR] Retorna caminho POSIX relativo à raiz do projeto para portabilidade
    entre sistemas operacionais nos relatórios CSV/JSON.

    Parâmetros:
        path: Caminho de arquivo absoluto ou relativo.
        base_dir: Diretório base de referência (padrão: ``PROJECT_ROOT``).

    Retorno:
        String com caminho POSIX relativo (ou apenas nome do arquivo em fallback).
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
    [EN] Resolve a relative path against ``PROJECT_ROOT``; leave absolute paths intact.

    Args:
        rel_or_path: Relative or absolute path string/Path object.

    Returns:
        Resolved ``Path`` anchored at ``PROJECT_ROOT`` when relative.

    [PT-BR] Resolve caminho relativo a partir de ``PROJECT_ROOT``, preservando
    caminhos já absolutos.

    Parâmetros:
        rel_or_path: Caminho relativo ou absoluto.

    Retorno:
        Objeto ``Path`` resolvido.
    """
    p = Path(rel_or_path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict:
    """
    [EN] Load ``config_experimento.yaml`` with safe defaults via ``mve``.

    Args:
        config_path: Path to the YAML experiment configuration file.

    Returns:
        Parsed configuration dictionary.

    [PT-BR] Carrega ``config_experimento.yaml`` com fallback seguro via ``mve``.

    Parâmetros:
        config_path: Caminho para o arquivo YAML de configuração.

    Retorno:
        Dicionário de configuração carregado.
    """
    return mve.carregar_config_experimento(config_path)


def get_morphology_from_config(config: dict) -> mve.ParametrosMorfologia:
    """
    [EN] Build ``ParametrosMorfologia`` from YAML config or calibrated defaults.
    Controls morphological opening/closing and minimum connected-component area
    used to suppress single-pixel noise in semantic exclusion masks.

    Args:
        config: Experiment configuration dictionary.

    Returns:
        Populated ``mve.ParametrosMorfologia`` dataclass instance.

    [PT-BR] Extrai ``ParametrosMorfologia`` do YAML ou dos parâmetros calibrados
    para abertura, fechamento e remoção de ruídos em máscaras de exclusão.

    Parâmetros:
        config: Dicionário de configuração do experimento.

    Retorno:
        Instância de ``mve.ParametrosMorfologia``.
    """
    morph_cfg = config.get("exclusao_semantica", {}).get("morfologia", {})
    return mve.ParametrosMorfologia(
        kernel_formato=str(morph_cfg.get("kernel_formato", "rect")),
        kernel_tamanho=int(morph_cfg.get("kernel_tamanho", 3)),
        abertura_iteracoes=int(morph_cfg.get("abertura_iteracoes", 1)),
        fechamento_iteracoes=int(morph_cfg.get("fechamento_iteracoes", 1)),
        area_minima_px=int(morph_cfg.get("area_minima_px", 50)),
        aplicar_em_cultura=bool(morph_cfg.get("aplicar_em_cultura", True)),
        aplicar_em_invasora=bool(morph_cfg.get("aplicar_em_invasora", True)),
    )


def pack_mask(mask: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    [EN] Bit-pack a 2D boolean mask for 8x lower RAM footprint when caching 12 MP masks.

    Args:
        mask: 2D boolean (or convertible) array of shape ``(H, W)``.

    Returns:
        Tuple ``(packed_uint8_bits, (H, W))``.

    [PT-BR] Compacta máscara booleana 2D em vetor de bits (8x menor em RAM),
    viabilizando cache em memória de máscaras de alta resolução (12 MP).

    Parâmetros:
        mask: Matriz booleana 2D ``(H, W)``.

    Retorno:
        Tupla ``(bits_compactados, (H, W))``.
    """
    arr = np.asarray(mask, dtype=bool)
    return np.packbits(arr.ravel()), (int(arr.shape[0]), int(arr.shape[1]))


def unpack_mask(packed: Tuple[np.ndarray, Tuple[int, int]]) -> np.ndarray:
    """
    [EN] Restore a 2D boolean ``(H, W)`` mask from its bit-packed representation.

    Args:
        packed: Tuple ``(packed_uint8_bits, (H, W))`` returned by ``pack_mask``.

    Returns:
        2D boolean NumPy array of shape ``(H, W)``.

    [PT-BR] Descompacta vetor de bits para máscara booleana 2D ``(H, W)``.

    Parâmetros:
        packed: Tupla ``(bits_compactados, (H, W))`` gerada por ``pack_mask``.

    Retorno:
        Array booleano NumPy de formato ``(H, W)``.
    """
    bits, (h, w) = packed
    return np.unpackbits(bits, count=h * w).astype(bool).reshape((h, w))


def decode_rle_mask(rle: Dict[str, Any], default_order: str = "C") -> np.ndarray:
    """
    [EN] Decode an uncompressed RLE mask (``'C'`` or ``'F'`` order) or COCO compressed RLE.
    Under the repository contract (``rle_order: "C"``), ``counts`` is an alternating
    list ``[zeros, ones, zeros, ...]`` always starting with a zero run.

    Args:
        rle: Dictionary with keys ``size: [H, W]``, ``counts``, and optional ``order``.
        default_order: Memory layout order when omitted from ``rle`` (``"C"`` or ``"F"``).

    Returns:
        2D boolean mask array of shape ``(H, W)``.

    [PT-BR] Decodifica RLE descomprimido em ordem ``'C'`` ou ``'F'``, ou RLE
    comprimido COCO. No contrato padrão do projeto (``rle_order: "C"``), ``counts``
    é uma lista de inteiros alternando ``[zeros, uns, zeros, ...]`` iniciando em zeros.

    Parâmetros:
        rle: Dicionário com chaves ``size: [H, W]``, ``counts`` e ``order`` opcional.
        default_order: Ordem padrão caso ausente em ``rle`` (``"C"`` ou ``"F"``).

    Retorno:
        Máscara booleana 2D ``(H, W)``.
    """
    size = rle.get("size", [0, 0])
    h, w = int(size[0]), int(size[1])
    counts = rle.get("counts", [])
    if isinstance(counts, (str, bytes)):
        try:
            from pycocotools import mask as coco_mask  # type: ignore

            encoded = {"size": [h, w], "counts": counts.encode("utf-8") if isinstance(counts, str) else counts}
            return coco_mask.decode(encoded) > 0
        except ImportError as exc:
            raise RuntimeError(
                "RLE comprimido COCO requer 'pycocotools' instalado."
            ) from exc

    order = str(rle.get("order", default_order)).upper()
    if order not in ("C", "F"):
        order = "C"

    flat = np.zeros(h * w, dtype=bool)
    idx = 0
    val = False
    for run in counts:
        c = int(run)
        if val and c > 0:
            flat[idx : min(h * w, idx + c)] = True
        idx += c
        val = not val
    return flat.reshape((h, w), order=order)


def mask_tight_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """
    [EN] Return the tight axis-aligned bounding box ``(x0, y0, x1, y1)`` of foreground pixels.
    Used to accelerate pairwise instance IoU computation via bbox pruning.

    Args:
        mask: 2D boolean foreground mask.

    Returns:
        Half-open pixel coordinates ``(x0, y0, x1, y1)``, or ``(0, 0, 0, 0)`` if empty.

    [PT-BR] Retorna a bounding box exata ``(x0, y0, x1, y1)`` da máscara booleana,
    usada para poda rápida no cálculo da matriz de IoU entre instâncias.

    Parâmetros:
        mask: Máscara booleana 2D de primeiro plano.

    Retorno:
        Coordenadas ``(x0, y0, x1, y1)`` ou ``(0, 0, 0, 0)`` se a máscara for vazia.
    """
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return (0, 0, 0, 0)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


# =============================================================================
# [EN] Crop Pixel, Boundary & Instance Metrics | [PT-BR] Métricas de Cultura (Pixel/Borda/Instância)
# =============================================================================
def compute_crop_pixel_metrics(pred_mask: np.ndarray, gold_mask: np.ndarray) -> Dict[str, float]:
    """
    [EN] Compute binary pixel-level crop segmentation metrics.
    Computes foreground IoU, binary mIoU (mean of crop and background IoU), Dice/F1,
    Precision, and Recall (primary metric for herbicide phytotoxicity protection).

    Args:
        pred_mask: Predicted boolean crop mask ``(H, W)``.
        gold_mask: Ground-truth boolean crop mask ``(H, W)``.

    Returns:
        Dictionary containing ``tp_px``, ``fp_px``, ``fn_px``, ``iou_cultura``,
        ``miou_binario``, ``dice_cultura``, ``f1_pixel_cultura``,
        ``precisao_pixel_cultura``, and ``recall_pixel_cultura``.

    [PT-BR] Calcula mIoU binário, IoU da cultura, Dice (F1), Precisão e Recall no
    nível de pixel. O Recall da cultura é a métrica prioritária para proteção
    contra fitotoxicidade em pulverização seletiva.

    Parâmetros:
        pred_mask: Máscara booleana prevista da cultura ``(H, W)``.
        gold_mask: Máscara booleana padrão-ouro da cultura ``(H, W)``.

    Retorno:
        Dicionário com contagens TP/FP/FN e métricas pixel-a-pixel.
    """
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gold_mask, dtype=bool)
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & (~g)))
    fn = int(np.count_nonzero((~p) & g))
    tn = int(p.size - tp - fp - fn)

    union_fg = tp + fp + fn
    iou_fg = float(tp) / float(union_fg) if union_fg > 0 else 1.0
    union_bg = tn + fp + fn
    iou_bg = float(tn) / float(union_bg) if union_bg > 0 else 1.0
    miou_bin = 0.5 * (iou_fg + iou_bg)

    denom_dice = 2 * tp + fp + fn
    dice = (2.0 * float(tp)) / float(denom_dice) if denom_dice > 0 else 1.0

    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 1.0

    return {
        "tp_px": float(tp),
        "fp_px": float(fp),
        "fn_px": float(fn),
        "iou_cultura": iou_fg,
        "miou_binario": miou_bin,
        "dice_cultura": dice,
        "f1_pixel_cultura": dice,
        "precisao_pixel_cultura": precision,
        "recall_pixel_cultura": recall,
    }


def compute_boundary_fscore(
    pred_mask: np.ndarray, gold_mask: np.ndarray, tolerance_px: int = 5
) -> Dict[str, float]:
    """
    [EN] Compute the morphological Boundary F-score (BF-score) within ``tolerance_px``.
    Extracts 1-pixel inner contours via ``M ^ erode(M)`` (4-connected cross kernel)
    and dilates with an elliptical disk of radius ``tolerance_px`` before computing
    boundary precision and recall. Evaluates edge fidelity near crop canopies.

    Args:
        pred_mask: Predicted boolean crop mask ``(H, W)``.
        gold_mask: Ground-truth boolean crop mask ``(H, W)``.
        tolerance_px: Spatial matching tolerance in pixels (default: 5 px).

    Returns:
        Dictionary with ``boundary_precision``, ``boundary_recall``, and ``boundary_f1``.

    [PT-BR] Calcula o Boundary F-score (BF-score) com tolerância morfológica
    ``tolerance_px``. Extrai contornos internos de 1 pixel (``M ^ erode(M)``) e
    dilata com disco elíptico de raio ``tolerance_px`` antes do pareamento de
    precisão e revocação.

    Parâmetros:
        pred_mask: Máscara booleana prevista ``(H, W)``.
        gold_mask: Máscara booleana padrão-ouro ``(H, W)``.
        tolerance_px: Tolerância espacial de borda em pixels (padrão: 5 px).

    Retorno:
        Dicionário com ``boundary_precision``, ``boundary_recall`` e ``boundary_f1``.
    """
    p_u8 = np.asarray(pred_mask, dtype=np.uint8)
    g_u8 = np.asarray(gold_mask, dtype=np.uint8)

    k_bound = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    b_p = (p_u8 ^ cv2.erode(p_u8, k_bound)) > 0
    b_g = (g_u8 ^ cv2.erode(g_u8, k_bound)) > 0

    n_bp = int(np.count_nonzero(b_p))
    n_bg = int(np.count_nonzero(b_g))
    if n_bp == 0 and n_bg == 0:
        return {"boundary_precision": 1.0, "boundary_recall": 1.0, "boundary_f1": 1.0}
    if n_bp == 0 or n_bg == 0:
        return {"boundary_precision": 0.0, "boundary_recall": 0.0, "boundary_f1": 0.0}

    tol = max(0, int(tolerance_px))
    if tol > 0:
        k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
        dil_g = cv2.dilate(b_g.astype(np.uint8), k_tol) > 0
        dil_p = cv2.dilate(b_p.astype(np.uint8), k_tol) > 0
    else:
        dil_g = b_g
        dil_p = b_p

    b_prec = float(np.count_nonzero(b_p & dil_g)) / float(n_bp)
    b_rec = float(np.count_nonzero(b_g & dil_p)) / float(n_bg)
    bf1 = (2.0 * b_prec * b_rec / (b_prec + b_rec)) if (b_prec + b_rec) > 0 else 0.0
    return {
        "boundary_precision": b_prec,
        "boundary_recall": b_rec,
        "boundary_f1": bf1,
    }


def compute_instance_iou_matrix(
    pred_masks: Sequence[np.ndarray],
    pred_boxes: Sequence[Tuple[int, int, int, int]],
    pred_areas: Sequence[int],
    gt_masks: Sequence[np.ndarray],
    gt_boxes: Sequence[Tuple[int, int, int, int]],
    gt_areas: Sequence[int],
) -> np.ndarray:
    """
    [EN] Compute the exact pairwise instance IoU matrix ``(N_pred, N_gt)``.
    Uses bounding-box intersection pruning and sliced NumPy operations so disjoint
    12 MP instances incur zero full-frame allocations.

    Args:
        pred_masks: Predicted boolean instance masks.
        pred_boxes: Tight bounding boxes ``(x0, y0, x1, y1)`` for each prediction.
        pred_areas: Pixel area of each predicted instance.
        gt_masks: Ground-truth boolean instance masks.
        gt_boxes: Tight bounding boxes for each GT instance.
        gt_areas: Pixel area of each GT instance.

    Returns:
        Float64 IoU matrix of shape ``(len(pred_masks), len(gt_masks))``.

    [PT-BR] Calcula matriz exata de IoU ``(N_pred x N_gt)`` com poda rápida por
    caixa delimitadora e fatiamento local (sem alocações globais desnecessárias).

    Parâmetros:
        pred_masks: Máscaras booleanas das instâncias previstas.
        pred_boxes: Caixas delimitadoras exatas das predições.
        pred_areas: Áreas em pixels das predições.
        gt_masks: Máscaras booleanas das instâncias GT.
        gt_boxes: Caixas delimitadoras exatas do GT.
        gt_areas: Áreas em pixels do GT.

    Retorno:
        Matriz float64 de IoU com formato ``(N_pred, N_gt)``.
    """
    n_p = len(pred_masks)
    n_g = len(gt_masks)
    iou_mat = np.zeros((n_p, n_g), dtype=np.float64)
    if n_p == 0 or n_g == 0:
        return iou_mat

    for i in range(n_p):
        px0, py0, px1, py1 = pred_boxes[i]
        pa = pred_areas[i]
        if pa <= 0:
            continue
        pm = pred_masks[i]
        for j in range(n_g):
            gx0, gy0, gx1, gy1 = gt_boxes[j]
            ga = gt_areas[j]
            if ga <= 0:
                continue
            ix0 = max(px0, gx0)
            iy0 = max(py0, gy0)
            ix1 = min(px1, gx1)
            iy1 = min(py1, gy1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter = int(np.count_nonzero(pm[iy0:iy1, ix0:ix1] & gt_masks[j][iy0:iy1, ix0:ix1]))
            if inter > 0:
                union = pa + ga - inter
                if union > 0:
                    iou_mat[i, j] = float(inter) / float(union)
    return iou_mat


def match_predictions_greedy(
    iou_matrix: np.ndarray, iou_thresholds: Sequence[float]
) -> Dict[float, np.ndarray]:
    """
    [EN] Perform greedy one-to-one matching (highest-score first) across IoU thresholds.
    Follows the COCO evaluation convention: predictions must arrive pre-sorted by
    descending confidence score.

    Args:
        iou_matrix: Pairwise IoU matrix ``(N_pred, N_gt)`` sorted by descending score.
        iou_thresholds: Sequence of IoU thresholds (e.g., ``0.50..0.95``).

    Returns:
        Mapping ``threshold -> int32 TP indicator array`` of length ``N_pred``.

    [PT-BR] Realiza pareamento guloso um-para-um (ordem decrescente de escore)
    entre predições e GT para cada limiar de IoU em ``iou_thresholds``.

    Parâmetros:
        iou_matrix: Matriz de IoU ``(N_pred, N_gt)`` ordenada por escore decrescente.
        iou_thresholds: Sequência de limiares de IoU (ex.: ``0.50..0.95``).

    Retorno:
        Dicionário ``limiar -> vetor int32 de indicadores TP`` de comprimento ``N_pred``.
    """
    n_p, n_g = iou_matrix.shape
    matches: Dict[float, np.ndarray] = {}
    for thr in iou_thresholds:
        tp = np.zeros(n_p, dtype=np.int32)
        if n_p > 0 and n_g > 0:
            matched_gt = np.zeros(n_g, dtype=bool)
            for i in range(n_p):
                best_j = -1
                best_iou = float(thr) - 1e-12
                row = iou_matrix[i]
                for j in range(n_g):
                    if not matched_gt[j] and row[j] >= best_iou:
                        best_iou = float(row[j])
                        best_j = j
                if best_j >= 0:
                    tp[i] = 1
                    matched_gt[best_j] = True
        matches[float(thr)] = tp
    return matches


def compute_coco_ap_101(
    scores: np.ndarray, tp_flags: np.ndarray, total_gt: int
) -> float:
    """
    [EN] Compute COCO-style 101-point interpolated Average Precision over ``[0.00..1.00]``.
    Applies a monotonic decreasing precision envelope (``mpre``) before sampling at
    101 evenly spaced recall thresholds.

    Args:
        scores: 1D array of prediction confidence scores.
        tp_flags: 1D binary array (1 = true positive, 0 = false positive).
        total_gt: Total number of ground-truth instances in scope.

    Returns:
        Interpolated AP value in ``[0, 1]``, or ``NaN`` when ``total_gt <= 0``.

    [PT-BR] Calcula Average Precision com interpolação COCO de 101 pontos em
    ``[0.00..1.00]``, usando envelope monotônico decrescente de precisão.

    Parâmetros:
        scores: Vetor 1D de escores de confiança das predições.
        tp_flags: Vetor 1D binário (1 = verdadeiro positivo, 0 = falso positivo).
        total_gt: Total de instâncias padrão-ouro no escopo avaliado.

    Retorno:
        AP interpolado em ``[0, 1]``, ou ``NaN`` quando ``total_gt <= 0``.
    """
    if total_gt <= 0:
        return float("nan")
    if scores.size == 0:
        return 0.0

    order = np.argsort(-scores, kind="mergesort")
    tp_sorted = tp_flags[order].astype(np.float64)
    fp_sorted = 1.0 - tp_sorted

    tp_cum = np.cumsum(tp_sorted)
    fp_cum = np.cumsum(fp_sorted)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mpre = np.maximum.accumulate(precisions[::-1])[::-1]
    recall_grid = np.linspace(0.0, 1.0, 101)
    ap_vals = np.zeros_like(recall_grid)
    for idx, r_thr in enumerate(recall_grid):
        pos = np.searchsorted(recalls, r_thr, side="left")
        if pos < mpre.size:
            ap_vals[idx] = mpre[pos]
    return float(np.mean(ap_vals))


def compute_operating_prf(
    n_tp: int, n_pred: int, n_gt: int
) -> Tuple[float, float, float]:
    """
    [EN] Compute instance-level Precision, Recall, and F1 at a fixed operating point.

    Args:
        n_tp: Count of matched true-positive instances.
        n_pred: Total count of predicted instances above the calibrated threshold.
        n_gt: Total count of ground-truth instances.

    Returns:
        Tuple ``(precision, recall, f1)``.

    [PT-BR] Calcula Precisão, Recall e F1 no nível de instância para um ponto de
    operação fixo.

    Parâmetros:
        n_tp: Quantidade de instâncias verdadeiro-positivas pareadas.
        n_pred: Total de instâncias previstas acima do limiar calibrado.
        n_gt: Total de instâncias padrão-ouro.

    Retorno:
        Tupla ``(precisao, recall, f1)``.
    """
    prec = float(n_tp) / float(n_pred) if n_pred > 0 else (1.0 if n_gt == 0 else 0.0)
    rec = float(n_tp) / float(n_gt) if n_gt > 0 else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


# =============================================================================
# [EN] Semantic Weed Exclusion & Error Decomposition | [PT-BR] Exclusão Semântica e Decomposição
# =============================================================================
def compute_weed_exclusion_metrics(
    v_mask: np.ndarray,
    pred_crop_mask: np.ndarray,
    gold_crop_mask: np.ndarray,
    gold_weed_mask: np.ndarray,
    morph_params: mve.ParametrosMorfologia,
    metodo_v: str,
) -> Dict[str, Any]:
    """
    [EN] Compute surrogate weed-detection metrics under ``M_weed = V \\ M_crop``.
    In addition to surrogate IoU/Dice/Precision/Recall against ``G_weed^V``,
    calculates the manuscript's key phytotoxicity-risk metric, crop-to-weed
    leakage rate ``L_{c->w}``:
        ``L_{c->w} = |P_weed^V ∩ (V ∩ G_crop)| / |V ∩ G_crop|``.

    Args:
        v_mask: Binary vegetation mask ``V`` (HSV, ExG, hybrid, or SAM 3.1 text).
        pred_crop_mask: Predicted binary crop mask ``M_crop^{pred}``.
        gold_crop_mask: Ground-truth binary crop mask ``G_crop``.
        gold_weed_mask: Oracle surrogate weed mask ``G_weed^V = V \\ G_crop``.
        morph_params: Morphological post-processing parameters (applied to weeds only).
        metodo_v: Identifier of the vegetation-mask method ``V``.

    Returns:
        Dictionary containing ``pred_weed_mask``, leakage rates, surrogate
        IoU/Dice/Precision/Recall, and signed/absolute/relative weed area errors.

    [PT-BR] Calcula todas as métricas substitutas de plantas invasoras sob
    ``M_invasora = V - M_cultura``, incluindo a taxa de vazamento cultura->invasora
    ``L_{c->w}`` (risco de fitotoxicidade por pulverização sobre a cultura).

    Parâmetros:
        v_mask: Máscara binária de vegetação ``V``.
        pred_crop_mask: Máscara binária prevista da cultura.
        gold_crop_mask: Máscara binária padrão-ouro da cultura.
        gold_weed_mask: Máscara substituta padrão-ouro ``G_inv^V = V - G_cultura``.
        morph_params: Parâmetros morfológicos (aplicados apenas à invasora aqui).
        metodo_v: Identificador do método de máscara de vegetação ``V``.

    Retorno:
        Dicionário com ``pred_weed_mask``, taxas de vazamento, IoU/Dice/Precisão/Recall
        substitutos e erros de área invasora (assinado, absoluto e relativo).
    """
    # Aplica exclusão semântica com morfologia na máscara de invasora prevista
    # (M_cultura_prevista já foi tratada no cache ou limiar, mas reforçamos simetria).
    morph_weed_only = mve.ParametrosMorfologia(
        kernel_formato=morph_params.kernel_formato,
        kernel_tamanho=morph_params.kernel_tamanho,
        abertura_iteracoes=morph_params.abertura_iteracoes,
        fechamento_iteracoes=morph_params.fechamento_iteracoes,
        area_minima_px=morph_params.area_minima_px,
        aplicar_em_cultura=False,
        aplicar_em_invasora=morph_params.aplicar_em_invasora,
    )
    res_pred = mve.aplicar_exclusao_semantica(
        mascara_vegetacao=v_mask,
        mascara_cultura=pred_crop_mask,
        metodo_v=metodo_v,
        morph_params=morph_weed_only,
    )
    pred_weed = res_pred.mascara_invasora
    total_px = int(v_mask.size)

    # [EN] Crop-to-weed leakage L_{c->w}: fraction of green GT crop pixels mislabeled as weed
    # [PT-BR] Vazamento cultura -> invasora L_{c->w}: fração de pixels verdes da cultura gold rotulados como invasora
    green_crop_gold = v_mask & gold_crop_mask
    n_green_crop_gold = int(np.count_nonzero(green_crop_gold))
    n_leak_green = int(np.count_nonzero(pred_weed & green_crop_gold))
    vazamento_c2w = (
        float(n_leak_green) / float(n_green_crop_gold) if n_green_crop_gold > 0 else 0.0
    )

    n_crop_gold = int(np.count_nonzero(gold_crop_mask))
    n_leak_total_crop = int(np.count_nonzero(pred_weed & gold_crop_mask))
    vazamento_total = (
        float(n_leak_total_crop) / float(n_crop_gold) if n_crop_gold > 0 else 0.0
    )

    # IoU, Dice, Precisão e Recall substitutos entre M_inv_prev e M_inv_gold
    tp_w = int(np.count_nonzero(pred_weed & gold_weed_mask))
    fp_w = int(np.count_nonzero(pred_weed & (~gold_weed_mask)))
    fn_w = int(np.count_nonzero((~pred_weed) & gold_weed_mask))

    union_w = tp_w + fp_w + fn_w
    iou_sub = float(tp_w) / float(union_w) if union_w > 0 else 1.0
    denom_dice_w = 2 * tp_w + fp_w + fn_w
    dice_sub = (2.0 * float(tp_w)) / float(denom_dice_w) if denom_dice_w > 0 else 1.0
    prec_w = float(tp_w) / float(tp_w + fp_w) if (tp_w + fp_w) > 0 else (1.0 if fn_w == 0 else 0.0)
    rec_w = float(tp_w) / float(tp_w + fn_w) if (tp_w + fn_w) > 0 else 1.0

    area_pred_px = int(np.count_nonzero(pred_weed))
    area_gold_px = int(np.count_nonzero(gold_weed_mask))
    area_pred_pct = (float(area_pred_px) / float(total_px) * 100.0) if total_px > 0 else 0.0
    area_gold_pct = (float(area_gold_px) / float(total_px) * 100.0) if total_px > 0 else 0.0
    erro_area_pct = area_pred_pct - area_gold_pct
    erro_abs_area_pct = abs(erro_area_pct)
    erro_rel_area = abs(area_pred_px - area_gold_px) / float(max(1, area_gold_px))

    return {
        "pred_weed_mask": pred_weed,
        "vazamento_cultura_invasora": vazamento_c2w,
        "vazamento_sobre_cultura_total": vazamento_total,
        "iou_invasora_substituto": iou_sub,
        "dice_invasora_substituto": dice_sub,
        "precisao_invasora_substituta": prec_w,
        "recall_invasora_substituto": rec_w,
        "area_invasora_gold_pct": area_gold_pct,
        "area_invasora_pred_pct": area_pred_pct,
        "erro_area_invasora_pct": erro_area_pct,
        "erro_abs_area_invasora_pct": erro_abs_area_pct,
        "erro_rel_area_invasora": erro_rel_area,
    }


def compute_formal_error_decomposition(
    v_mask: np.ndarray,
    pred_crop_mask: np.ndarray,
    gold_crop_mask: np.ndarray,
    pred_weed_mask: np.ndarray,
    gold_weed_mask: np.ndarray,
    real_weed_mask: np.ndarray,
) -> Dict[str, float]:
    """
    [EN] Compute the exact orthogonal error decomposition (Manuscript Equation 11):
        ``eps_total = eps_crop + eps_V - eps_inter``
    where (normalized by total image area ``H * W``):
        ``eps_total = |P_weed^V XOR G_real| / (H * W)``
        ``eps_crop  = |P_weed^V XOR G_weed^V| / (H * W)``
        ``eps_V     = |G_weed^V XOR G_real| / (H * W)``
        ``eps_inter = 2 * |(P_weed^V XOR G_weed^V) AND (G_weed^V XOR G_real)| / (H * W)``
    The identity holds algebraically for any binary masks and separates errors
    originating from the crop segmenter versus the vegetation filter ``V``.
    Also reports directional components (FN crop leakage, FP crop absorption,
    V FP substrate/moss artifacts, V FN missed weeds) and direct metrics vs. ``G_real``.

    Args:
        v_mask: Binary vegetation mask ``V``.
        pred_crop_mask: Predicted crop mask ``M_crop^{pred}``.
        gold_crop_mask: Ground-truth crop mask ``G_crop``.
        pred_weed_mask: Predicted weed exclusion mask ``P_weed^V``.
        gold_weed_mask: Oracle exclusion mask ``G_weed^V``.
        real_weed_mask: Independent manual weed mask ``G_real``.

    Returns:
        Dictionary of normalized error terms, identity residual, attribution shares,
        directional components, and direct weed-vs-``G_real`` metrics.

    [PT-BR] Calcula a decomposição ortogonal exata do erro (Equação 11 do manuscrito):
        ``eps_total = eps_cultura + eps_V - eps_inter``
    separando rigorosamente o erro do segmentador da cultura (``eps_cultura``) do
    erro intrínseco da máscara de vegetação ``V`` (``eps_V``), descontada a
    interseção de cancelamento ``eps_inter``. Também reporta parcelas direcionais
    (vazamento FN vs absorção FP em V, e FP vs FN de V) e métricas diretas contra
    a máscara humana real ``G_real``.

    Parâmetros:
        v_mask: Máscara binária de vegetação ``V``.
        pred_crop_mask: Máscara prevista da cultura.
        gold_crop_mask: Máscara padrão-ouro da cultura.
        pred_weed_mask: Máscara prevista de invasoras ``P_inv^V``.
        gold_weed_mask: Máscara oráculo ``G_inv^V``.
        real_weed_mask: Máscara manual independente ``G_real``.

    Retorno:
        Dicionário com termos de erro normalizados, resíduo da identidade algébrica,
        frações de atribuição, parcelas direcionais e métricas reais de invasoras.
    """
    total_px = float(max(1, v_mask.size))
    err_total_mask = pred_weed_mask ^ real_weed_mask
    err_crop_mask = pred_weed_mask ^ gold_weed_mask
    err_v_mask = gold_weed_mask ^ real_weed_mask
    inter_mask = err_crop_mask & err_v_mask

    eps_total = float(np.count_nonzero(err_total_mask)) / total_px
    eps_cultura = float(np.count_nonzero(err_crop_mask)) / total_px
    eps_v = float(np.count_nonzero(err_v_mask)) / total_px
    eps_inter = 2.0 * float(np.count_nonzero(inter_mask)) / total_px

    # Parcelas explicativas diretas (sem pós-processamento adicional da invasora)
    fn_cultura_em_v = float(np.count_nonzero((gold_crop_mask & (~pred_crop_mask)) & v_mask)) / total_px
    fp_cultura_em_v = float(np.count_nonzero((pred_crop_mask & (~gold_crop_mask)) & v_mask)) / total_px
    fp_v_substrato = float(np.count_nonzero(gold_weed_mask & (~real_weed_mask))) / total_px
    fn_v_omitida = float(np.count_nonzero((~gold_weed_mask) & real_weed_mask)) / total_px

    # Métricas diretas de P_inv^V contra a máscara humana real G_real
    tp_wr = int(np.count_nonzero(pred_weed_mask & real_weed_mask))
    fp_wr = int(np.count_nonzero(pred_weed_mask & (~real_weed_mask)))
    fn_wr = int(np.count_nonzero((~pred_weed_mask) & real_weed_mask))
    union_wr = tp_wr + fp_wr + fn_wr
    iou_wr = float(tp_wr) / float(union_wr) if union_wr > 0 else 1.0
    denom_dice_wr = 2 * tp_wr + fp_wr + fn_wr
    dice_wr = (2.0 * float(tp_wr)) / float(denom_dice_wr) if denom_dice_wr > 0 else 1.0
    prec_wr = float(tp_wr) / float(tp_wr + fp_wr) if (tp_wr + fp_wr) > 0 else (1.0 if fn_wr == 0 else 0.0)
    rec_wr = float(tp_wr) / float(tp_wr + fn_wr) if (tp_wr + fn_wr) > 0 else 1.0
    area_real_pct = float(np.count_nonzero(real_weed_mask)) / total_px * 100.0
    area_pred_pct = float(np.count_nonzero(pred_weed_mask)) / total_px * 100.0

    return {
        "eps_total": eps_total,
        "eps_cultura": eps_cultura,
        "eps_V": eps_v,
        "eps_inter": eps_inter,
        "erro_identidade_decomp": abs(eps_total - (eps_cultura + eps_v - eps_inter)),
        "frac_erro_atribuivel_cultura": (eps_cultura / (eps_cultura + eps_v)) if (eps_cultura + eps_v) > 0 else 0.0,
        "frac_erro_atribuivel_V": (eps_v / (eps_cultura + eps_v)) if (eps_cultura + eps_v) > 0 else 0.0,
        "eps_cultura_fn_vazamento": fn_cultura_em_v,
        "eps_cultura_fp_absorcao": fp_cultura_em_v,
        "eps_V_fp_artefato": fp_v_substrato,
        "eps_V_fn_omitida": fn_v_omitida,
        "iou_invasora_real": iou_wr,
        "dice_invasora_real": dice_wr,
        "precisao_invasora_real": prec_wr,
        "recall_invasora_real": rec_wr,
        "area_invasora_real_pct": area_real_pct,
        "area_invasora_pred_pct": area_pred_pct,
        "erro_area_invasora_real_pct": area_pred_pct - area_real_pct,
    }


def load_real_weed_mask(
    audit_masks_dir: Path, image_id: str, height: int, width: int
) -> Optional[np.ndarray]:
    """
    [EN] Load an independent manually annotated weed mask (``G_real``) for ``image_id``.
    Checks ``<image_id>_weed_real.png`` and ``<image_id>.png``; resizes with nearest
    neighbor if dimensions differ from ``(height, width)``.

    Args:
        audit_masks_dir: Directory containing manual binary weed masks.
        image_id: Unique image identifier stem.
        height: Expected mask height in pixels.
        width: Expected mask width in pixels.

    Returns:
        Boolean array ``(height, width)``, or ``None`` if no manual mask exists.

    [PT-BR] Carrega máscara binária manual de invasoras (``G_real``) para um ``image_id``,
    aceitando ``<image_id>_weed_real.png`` ou ``<image_id>.png``.

    Parâmetros:
        audit_masks_dir: Diretório com máscaras manuais binárias.
        image_id: Identificador único da imagem.
        height: Altura esperada em pixels.
        width: Largura esperada em pixels.

    Retorno:
        Array booleano ``(height, width)`` ou ``None`` caso ausente.
    """
    if not audit_masks_dir.is_dir():
        return None
    for cand_name in (f"{image_id}_weed_real.png", f"{image_id}.png"):
        cand_p = audit_masks_dir / cand_name
        if cand_p.is_file():
            rm = cv2.imread(str(cand_p), cv2.IMREAD_GRAYSCALE) > 0
            if rm.shape[:2] != (height, width):
                rm = (
                    cv2.resize(
                        rm.astype(np.uint8),
                        (width, height),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 0
                )
            return rm
    return None


def compute_oracle_v_validation(
    gt_cache: Dict[str, dict],
    metodos_v: Sequence[str],
    audit_masks_dir: Path,
) -> List[dict]:
    """
    [EN] Validate the oracle semantic exclusion ``G_weed^V = V \\ G_crop`` against
    independent human weed masks ``G_real`` across all manually audited images.
    Quantifies intrinsic error ``eps_V`` decomposed into substrate/moss false
    positives (``eps_V_fp_artefato``) and missed weeds (``eps_V_fn_omitida``).

    Args:
        gt_cache: Bit-packed ground-truth cache built by ``build_ground_truth_cache``.
        metodos_v: Vegetation-mask methods ``V`` to audit (e.g., ``hsv``, ``exg``, ``sam31_texto``).
        audit_masks_dir: Directory containing manual ``G_real`` PNG masks.

    Returns:
        List of per-(image, ``metodo_v``) oracle validation dictionaries.

    [PT-BR] Valida o oráculo da exclusão semântica ``G_inv^V = V \\ G_c`` contra a
    máscara humana independente ``G_inv^real`` em todas as imagens auditadas
    manualmente, decompondo ``eps_V`` em artefatos FP e omissões FN.

    Parâmetros:
        gt_cache: Cache compactado de máscaras padrão-ouro.
        metodos_v: Métodos de máscara de vegetação ``V`` a validar.
        audit_masks_dir: Diretório com máscaras manuais ``G_real``.

    Retorno:
        Lista de dicionários por par ``(imagem, metodo_v)``.
    """
    rows: List[dict] = []
    for img_id, entry in gt_cache.items():
        rec = entry["record"]
        h, w = entry["height"], entry["width"]
        real_weed = load_real_weed_mask(audit_masks_dir, img_id, h, w)
        if real_weed is None:
            continue
        total_px = float(max(1, h * w))
        area_real_pct = float(np.count_nonzero(real_weed)) / total_px * 100.0
        for mv in metodos_v:
            if mv not in entry["weed_gold_packed"]:
                continue
            gold_weed = unpack_mask(entry["weed_gold_packed"][mv])
            tp = int(np.count_nonzero(gold_weed & real_weed))
            fp = int(np.count_nonzero(gold_weed & (~real_weed)))
            fn = int(np.count_nonzero((~gold_weed) & real_weed))
            union = tp + fp + fn
            iou = float(tp) / float(union) if union > 0 else 1.0
            denom = 2 * tp + fp + fn
            dice = (2.0 * float(tp)) / float(denom) if denom > 0 else 1.0
            prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
            rec_w = float(tp) / float(tp + fn) if (tp + fn) > 0 else 1.0
            eps_v = float(fp + fn) / total_px
            rows.append(
                {
                    "image_id": img_id,
                    "categoria": rec["categoria"],
                    "metodo_v": mv,
                    "area_real_pct": round(area_real_pct, 6),
                    "area_v_inv_pct": round(float(np.count_nonzero(gold_weed)) / total_px * 100.0, 6),
                    "iou_v_real": round(iou, 8),
                    "dice_v_real": round(dice, 8),
                    "precisao_v_real": round(prec, 8),
                    "recall_v_real": round(rec_w, 8),
                    "eps_V": round(eps_v, 8),
                    "eps_V_fp_artefato": round(float(fp) / total_px, 8),
                    "eps_V_fn_omitida": round(float(fn) / total_px, 8),
                }
            )
    return rows


def evaluate_image_across_experiments_decomp(
    img_rec: dict,
    gt_entry: dict,
    experiments: Sequence[dict],
    metodos_v: Sequence[str],
    morph_params: mve.ParametrosMorfologia,
    split_name: str,
    audit_masks_dir: Path,
) -> List[dict]:
    """
    [EN] Compute the exact orthogonal error decomposition for a single audited image
    across all experiments using pre-allocated zero-allocation OpenCV uint8 buffers.
    Designed for multi-threaded execution (``ThreadPoolExecutor``): each worker thread
    unpacks ``G_crop``, ``V``, and ``G_real`` once and reuses scratch buffers across
    every experiment, avoiding repeated 12 MP heap allocations.

    Args:
        img_rec: Split manifest record for the audited image.
        gt_entry: Bit-packed ground-truth entry for this image.
        experiments: Discovered experiment entries from ``cache_predicoes/``.
        metodos_v: Vegetation-mask methods ``V`` to evaluate.
        morph_params: Morphological post-processing parameters.
        split_name: Dataset split subdirectory (e.g., ``"teste_30"``).
        audit_masks_dir: Directory containing manual ``G_real`` masks.

    Returns:
        List of error-decomposition rows covering all ``(experiment, metodo_v)`` pairs.

    [PT-BR] Calcula a decomposição ortogonal exata do erro para uma única imagem
    auditada ao longo de todos os experimentos com buffers OpenCV uint8 pré-alocados
    (zero-allocation por experimento), otimizando a execução multi-thread em imagens
    de 12 MP sem descompactações ou alocações repetidas.

    Parâmetros:
        img_rec: Registro do manifesto para a imagem auditada.
        gt_entry: Entrada compactada de ground-truth da imagem.
        experiments: Lista de experimentos descobertos em ``cache_predicoes/``.
        metodos_v: Métodos de máscara de vegetação ``V``.
        morph_params: Parâmetros morfológicos de pós-processamento.
        split_name: Nome do split avaliado (ex.: ``"teste_30"``).
        audit_masks_dir: Diretório com máscaras manuais ``G_real``.

    Retorno:
        Lista de dicionários com a decomposição para todos os pares ``(experimento, metodo_v)``.
    """
    img_id = img_rec["image_id"]
    cat = img_rec["categoria"]
    h, w = gt_entry["height"], gt_entry["width"]
    real_weed_mask = load_real_weed_mask(audit_masks_dir, img_id, h, w)
    if real_weed_mask is None:
        return []

    total_px_int = int(real_weed_mask.size)
    total_px = float(max(1, total_px_int))
    gold_crop_255 = np.where(unpack_mask(gt_entry["gold_crop_packed"]), np.uint8(255), np.uint8(0))
    real_255 = np.where(real_weed_mask, np.uint8(255), np.uint8(0))
    area_real_px = cv2.countNonZero(real_255)
    area_real_pct = float(area_real_px) / total_px * 100.0
    not_gold_crop_255 = cv2.bitwise_not(gold_crop_255)
    not_real_255 = cv2.bitwise_not(real_255)

    morph_weed_only = mve.ParametrosMorfologia(
        kernel_formato=morph_params.kernel_formato,
        kernel_tamanho=morph_params.kernel_tamanho,
        abertura_iteracoes=morph_params.abertura_iteracoes,
        fechamento_iteracoes=morph_params.fechamento_iteracoes,
        area_minima_px=morph_params.area_minima_px,
        aplicar_em_cultura=False,
        aplicar_em_invasora=morph_params.aplicar_em_invasora,
    )
    kernel = mve.construir_kernel_morfologico(
        morph_weed_only.kernel_formato, morph_weed_only.kernel_tamanho
    )

    def _fast_morph_weed_255(raw_255: np.ndarray, buf_255: np.ndarray) -> np.ndarray:
        """
        [EN] In-place morphological opening, closing, and small-component pruning on
        a uint8 {0, 255} weed mask using a caller-provided scratch buffer.

        Args:
            raw_255: Source binary uint8 mask ``(H, W)``.
            buf_255: Pre-allocated destination uint8 buffer ``(H, W)``.

        Returns:
            ``buf_255`` populated with the filtered binary weed mask.

        [PT-BR] Aplica abertura, fechamento morfológico e remoção de componentes
        pequenos in-place em máscara uint8 {0, 255} reutilizando buffer pré-alocado.

        Parâmetros:
            raw_255: Máscara binária uint8 de entrada ``(H, W)``.
            buf_255: Buffer uint8 de destino pré-alocado ``(H, W)``.

        Retorno:
            ``buf_255`` preenchido com a máscara filtrada.
        """
        if not morph_weed_only.aplicar_em_invasora or cv2.countNonZero(raw_255) == 0:
            np.copyto(buf_255, raw_255)
            return buf_255
        np.copyto(buf_255, raw_255)
        if morph_weed_only.abertura_iteracoes > 0:
            cv2.morphologyEx(
                buf_255, cv2.MORPH_OPEN, kernel, dst=buf_255,
                iterations=int(morph_weed_only.abertura_iteracoes),
            )
        if morph_weed_only.fechamento_iteracoes > 0:
            cv2.morphologyEx(
                buf_255, cv2.MORPH_CLOSE, kernel, dst=buf_255,
                iterations=int(morph_weed_only.fechamento_iteracoes),
            )
        if morph_weed_only.area_minima_px > 1 and cv2.countNonZero(buf_255) > 0:
            nl, lbl, st, _ = cv2.connectedComponentsWithStats(
                buf_255, connectivity=8, ltype=cv2.CV_32S
            )
            if nl > 1:
                areas = st[:, cv2.CC_STAT_AREA]
                small_ids = np.flatnonzero(areas[1:] < int(morph_weed_only.area_minima_px)) + 1
                for cid in small_ids:
                    x, y, bw, bh, _ = st[cid]
                    sub_lbl = lbl[y : y + bh, x : x + bw]
                    buf_255[y : y + bh, x : x + bw][sub_lbl == cid] = 0
            else:
                buf_255.fill(0)
        return buf_255

    # [EN] Pre-allocate per-thread OpenCV uint8 buffers (avoids repeated 12 MP heap allocations)
    # [PT-BR] Pré-aloca buffers OpenCV por thread (evita alocações 12MP repetidas)
    buf_pw = np.empty((h, w), dtype=np.uint8)
    buf_raw = np.empty((h, w), dtype=np.uint8)
    buf_tmp = np.empty((h, w), dtype=np.uint8)
    buf_crop_err = np.empty((h, w), dtype=np.uint8)
    buf_fn_base = np.empty((h, w), dtype=np.uint8)
    buf_fp_base = np.empty((h, w), dtype=np.uint8)
    buf_not_pred = np.empty((h, w), dtype=np.uint8)
    buf_pred = np.empty((h, w), dtype=np.uint8)

    # [EN] Pre-compute V-invariant terms once per (image, metodo_v) pair
    # [PT-BR] Pré-computa termos invariantes de V uma única vez por (imagem, metodo_v)
    v_ctx: Dict[str, dict] = {}
    for mv in metodos_v:
        if mv not in gt_entry["v_packed"]:
            continue
        v_255 = np.where(unpack_mask(gt_entry["v_packed"][mv]), np.uint8(255), np.uint8(0))
        gw_255 = np.where(unpack_mask(gt_entry["weed_gold_packed"][mv]), np.uint8(255), np.uint8(0))
        err_v_255 = cv2.bitwise_xor(gw_255, real_255)
        eps_v = float(cv2.countNonZero(err_v_255)) / total_px
        fp_v = float(cv2.countNonZero(cv2.bitwise_and(gw_255, not_real_255))) / total_px
        fn_v = float(cv2.countNonZero(cv2.bitwise_and(cv2.bitwise_not(gw_255), real_255))) / total_px
        empty_pw = np.empty((h, w), dtype=np.uint8)
        _fast_morph_weed_255(v_255, empty_pw)
        v_ctx[mv] = {
            "v_255": v_255,
            "gw_255": gw_255,
            "err_v_255": err_v_255,
            "eps_v": eps_v,
            "fp_v": fp_v,
            "fn_v": fn_v,
            "empty_pw_255": empty_pw,
        }

    out_rows: List[dict] = []
    for exp_entry in experiments:
        meta = exp_entry["meta"]
        exp_dir = exp_entry["exp_dir"]
        exp_id = str(meta.get("experimento_id", exp_dir.name))
        mask_path = exp_dir / split_name / f"{img_id}_mask.png"

        if mask_path.is_file():
            m_u8 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if m_u8 is None:
                raise RuntimeError(f"Erro ao ler máscara '{format_portable_path(mask_path)}'.")
            if m_u8.shape[:2] != (h, w):
                m_u8 = cv2.resize(m_u8, (w, h), interpolation=cv2.INTER_NEAREST)
            cv2.threshold(m_u8, 0, 255, cv2.THRESH_BINARY, dst=buf_pred)
            has_pred = cv2.countNonZero(buf_pred) > 0
        else:
            buf_pred.fill(0)
            has_pred = False

        if has_pred:
            cv2.bitwise_not(buf_pred, dst=buf_not_pred)
            cv2.bitwise_and(gold_crop_255, buf_not_pred, dst=buf_fn_base)
            cv2.bitwise_and(buf_pred, not_gold_crop_255, dst=buf_fp_base)
        else:
            np.copyto(buf_fn_base, gold_crop_255)
            buf_fp_base.fill(0)

        for mv, ctx in v_ctx.items():
            if has_pred:
                cv2.subtract(ctx["v_255"], buf_pred, dst=buf_raw)
                _fast_morph_weed_255(buf_raw, buf_pw)
                cv2.bitwise_and(buf_fn_base, ctx["v_255"], dst=buf_tmp)
                fn_cult_v = float(cv2.countNonZero(buf_tmp)) / total_px
                cv2.bitwise_and(buf_fp_base, ctx["v_255"], dst=buf_tmp)
                fp_cult_v = float(cv2.countNonZero(buf_tmp)) / total_px
                pw_255 = buf_pw
            else:
                pw_255 = ctx["empty_pw_255"]
                cv2.bitwise_and(buf_fn_base, ctx["v_255"], dst=buf_tmp)
                fn_cult_v = float(cv2.countNonZero(buf_tmp)) / total_px
                fp_cult_v = 0.0

            cv2.bitwise_xor(pw_255, real_255, dst=buf_tmp)
            eps_total = float(cv2.countNonZero(buf_tmp)) / total_px

            cv2.bitwise_xor(pw_255, ctx["gw_255"], dst=buf_crop_err)
            eps_cult = float(cv2.countNonZero(buf_crop_err)) / total_px

            eps_v = ctx["eps_v"]
            cv2.bitwise_and(buf_crop_err, ctx["err_v_255"], dst=buf_tmp)
            eps_inter = 2.0 * float(cv2.countNonZero(buf_tmp)) / total_px

            cv2.bitwise_and(pw_255, real_255, dst=buf_tmp)
            tp_wr = cv2.countNonZero(buf_tmp)
            area_pred_px = cv2.countNonZero(pw_255)
            fp_wr = area_pred_px - tp_wr
            fn_wr = area_real_px - tp_wr
            union_wr = tp_wr + fp_wr + fn_wr
            iou_wr = float(tp_wr) / float(union_wr) if union_wr > 0 else 1.0
            denom_d = 2 * tp_wr + fp_wr + fn_wr
            dice_wr = (2.0 * float(tp_wr)) / float(denom_d) if denom_d > 0 else 1.0
            prec_wr = float(tp_wr) / float(area_pred_px) if area_pred_px > 0 else (1.0 if fn_wr == 0 else 0.0)
            rec_wr = float(tp_wr) / float(area_real_px) if area_real_px > 0 else 1.0
            area_pred_pct = float(area_pred_px) / total_px * 100.0

            dec = {
                "eps_total": eps_total,
                "eps_cultura": eps_cult,
                "eps_V": eps_v,
                "eps_inter": eps_inter,
                "erro_identidade_decomp": abs(eps_total - (eps_cult + eps_v - eps_inter)),
                "frac_erro_atribuivel_cultura": (eps_cult / (eps_cult + eps_v)) if (eps_cult + eps_v) > 0 else 0.0,
                "frac_erro_atribuivel_V": (eps_v / (eps_cult + eps_v)) if (eps_cult + eps_v) > 0 else 0.0,
                "eps_cultura_fn_vazamento": fn_cult_v,
                "eps_cultura_fp_absorcao": fp_cult_v,
                "eps_V_fp_artefato": ctx["fp_v"],
                "eps_V_fn_omitida": ctx["fn_v"],
                "iou_invasora_real": iou_wr,
                "dice_invasora_real": dice_wr,
                "precisao_invasora_real": prec_wr,
                "recall_invasora_real": rec_wr,
                "area_invasora_real_pct": area_real_pct,
                "area_invasora_pred_pct": area_pred_pct,
                "erro_area_invasora_real_pct": area_pred_pct - area_real_pct,
            }
            out_rows.append(
                {
                    "experimento_id": exp_id,
                    "grupo": meta.get("grupo", ""),
                    "modelo": meta.get("modelo", ""),
                    "variante": meta.get("variante", ""),
                    "regime": meta.get("regime", ""),
                    "k": "" if meta.get("k") is None else meta.get("k"),
                    "seed": meta.get("seed", ""),
                    "prompt": meta.get("prompt", ""),
                    "metodo_v": mv,
                    "image_id": img_id,
                    "categoria": cat,
                    "is_proxy_nao_manual": False,
                    **{k: round(v, 8) for k, v in dec.items()},
                }
            )
    return out_rows


def evaluate_single_experiment_decomposition(
    exp_entry: dict,
    gt_cache: Dict[str, dict],
    metodos_v: Sequence[str],
    morph_params: mve.ParametrosMorfologia,
    split_name: str,
    audit_masks_dir: Path,
) -> List[dict]:
    """
    [EN] Run the formal error decomposition exclusively for one experiment across
    all audited images (reference non-buffered implementation).

    Args:
        exp_entry: Experiment entry dict with ``exp_dir`` and ``meta``.
        gt_cache: Bit-packed ground-truth cache.
        metodos_v: Vegetation-mask methods ``V`` to evaluate.
        morph_params: Morphological post-processing parameters.
        split_name: Split subdirectory name.
        audit_masks_dir: Directory containing manual ``G_real`` masks.

    Returns:
        List of per-(image, ``metodo_v``) error-decomposition dictionaries.

    [PT-BR] Executa exclusivamente a decomposição formal do erro para um experimento
    nas imagens auditadas manualmente (implementação de referência).

    Parâmetros:
        exp_entry: Dicionário do experimento contendo ``exp_dir`` e ``meta``.
        gt_cache: Cache compactado de máscaras padrão-ouro.
        metodos_v: Métodos de máscara de vegetação ``V``.
        morph_params: Parâmetros morfológicos.
        split_name: Nome do split avaliado.
        audit_masks_dir: Diretório com máscaras manuais ``G_real``.

    Retorno:
        Lista de dicionários com a decomposição por ``(imagem, metodo_v)``.
    """
    meta = exp_entry["meta"]
    exp_dir = exp_entry["exp_dir"]
    exp_id = str(meta.get("experimento_id", exp_dir.name))
    morph_weed_only = mve.ParametrosMorfologia(
        kernel_formato=morph_params.kernel_formato,
        kernel_tamanho=morph_params.kernel_tamanho,
        abertura_iteracoes=morph_params.abertura_iteracoes,
        fechamento_iteracoes=morph_params.fechamento_iteracoes,
        area_minima_px=morph_params.area_minima_px,
        aplicar_em_cultura=False,
        aplicar_em_invasora=morph_params.aplicar_em_invasora,
    )

    decomp_rows: List[dict] = []
    for img_id, entry in gt_cache.items():
        rec = entry["record"]
        cat = rec["categoria"]
        h, w = entry["height"], entry["width"]
        real_weed_mask = load_real_weed_mask(audit_masks_dir, img_id, h, w)
        if real_weed_mask is None:
            continue
        gold_crop = unpack_mask(entry["gold_crop_packed"])
        mask_path = exp_dir / split_name / f"{img_id}_mask.png"
        if mask_path.is_file():
            m_u8 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if m_u8 is None:
                raise RuntimeError(f"Erro ao ler máscara '{format_portable_path(mask_path)}'.")
            if m_u8.shape[:2] != (h, w):
                m_u8 = cv2.resize(m_u8, (w, h), interpolation=cv2.INTER_NEAREST)
            pred_mask = m_u8 > 0
        else:
            pred_mask = np.zeros((h, w), dtype=bool)
        for mv in metodos_v:
            if mv not in entry["v_packed"]:
                continue
            v_mask = unpack_mask(entry["v_packed"][mv])
            gold_weed = unpack_mask(entry["weed_gold_packed"][mv])
            res_pred = mve.aplicar_exclusao_semantica(
                mascara_vegetacao=v_mask,
                mascara_cultura=pred_mask,
                metodo_v=mv,
                morph_params=morph_weed_only,
            )
            dec = compute_formal_error_decomposition(
                v_mask=v_mask,
                pred_crop_mask=pred_mask,
                gold_crop_mask=gold_crop,
                pred_weed_mask=res_pred.mascara_invasora,
                gold_weed_mask=gold_weed,
                real_weed_mask=real_weed_mask,
            )
            decomp_rows.append(
                {
                    "experimento_id": exp_id,
                    "grupo": meta.get("grupo", ""),
                    "modelo": meta.get("modelo", ""),
                    "variante": meta.get("variante", ""),
                    "regime": meta.get("regime", ""),
                    "k": "" if meta.get("k") is None else meta.get("k"),
                    "seed": meta.get("seed", ""),
                    "prompt": meta.get("prompt", ""),
                    "metodo_v": mv,
                    "image_id": img_id,
                    "categoria": cat,
                    "is_proxy_nao_manual": False,
                    **{k: round(v, 8) for k, v in dec.items()},
                }
            )
    return decomp_rows


# =============================================================================
# [EN] Dataset Loading, GT Caching & Experiment Discovery | [PT-BR] Carregamento e Descoberta
# =============================================================================
def load_test_split_records(
    config: dict,
    split_name: str = "teste_30",
) -> List[dict]:
    """
    [EN] Load records from the stratified 70/30 split manifest and verify path
    consistency with ``teste_30_por_categoria/{baixa,media,alta}``.

    Args:
        config: Experiment configuration dictionary.
        split_name: Target split (``"teste_30"`` or ``"val_calibracao"``).

    Returns:
        List of validated image record dictionaries with resolved JPG/JSON paths.

    [PT-BR] Carrega registros do manifesto 70/30 e verifica coerência de caminhos
    com ``teste_30_por_categoria/{baixa,media,alta}``.

    Parâmetros:
        config: Dicionário de configuração do experimento.
        split_name: Split alvo (``"teste_30"`` ou ``"val_calibracao"``).

    Retorno:
        Lista de dicionários validados com caminhos JPG e JSON resolvidos.
    """
    caminhos = config.get("caminhos", {})
    manifest_csv = resolve_project_path(
        caminhos.get("manifest_split_csv", "Sumpatiens_70_30/manifest_split_70_30.csv")
    )
    treino_dir = resolve_project_path(caminhos.get("treino_70_dir", "Sumpatiens_70_30/treino_70"))
    teste_dir = resolve_project_path(caminhos.get("teste_30_dir", "Sumpatiens_70_30/teste_30"))
    teste_cat_dir = resolve_project_path(
        caminhos.get("teste_30_por_categoria_dir", "Sumpatiens_70_30/teste_30_por_categoria")
    )

    if not manifest_csv.is_file():
        raise FileNotFoundError(
            f"Manifesto não encontrado: '{format_portable_path(manifest_csv)}'. "
            "Execute 'python fontes/preparar_splits_e_fewshot.py' primeiro."
        )

    records: List[dict] = []
    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            row_split = row["split"].strip()
            row_subsplit = row["subsplit_treino"].strip()
            if split_name == "teste_30" and row_split != "teste_30":
                continue
            if split_name == "val_calibracao" and row_subsplit != "val_calibracao":
                continue

            base_dir = treino_dir if row_split == "treino_70" else teste_dir
            cat = row["categoria"].strip().lower()
            jpg_path = base_dir / row["filename_jpg"].strip()
            json_path = base_dir / row["filename_json"].strip()

            if row_split == "teste_30" and teste_cat_dir.is_dir():
                cat_jpg = teste_cat_dir / cat / row["filename_jpg"].strip()
                cat_json = teste_cat_dir / cat / row["filename_json"].strip()
                if cat_jpg.is_file() and cat_json.is_file():
                    jpg_path = cat_jpg
                    json_path = cat_json

            if not jpg_path.is_file() or not json_path.is_file():
                raise FileNotFoundError(
                    f"Par ausente no split '{split_name}': {format_portable_path(jpg_path)}"
                )

            records.append(
                {
                    "image_id": row["image_id"].strip(),
                    "categoria": cat,
                    "split": row_split,
                    "subsplit_treino": row_subsplit,
                    "session_date": row.get("session_date", "").strip(),
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "num_polygons": int(row["num_polygons"]),
                    "jpg_path": jpg_path,
                    "json_path": json_path,
                }
            )

    if not records:
        raise RuntimeError(f"Nenhum registro encontrado para split '{split_name}'.")
    return records


def build_ground_truth_cache(
    records: Sequence[dict],
    metodos_v: Sequence[str],
    params_hsv: mve.ParametrosHSV,
    params_exg: mve.ParametrosExG,
    morph_params: mve.ParametrosMorfologia,
    cache_root: Path,
    split_name: str,
) -> Dict[str, dict]:
    """
    [EN] Pre-load and bit-pack ground-truth crop masks (``G_c``), individual GT
    instances, vegetation masks ``V``, and oracle weed masks ``G_weed^V``.
    Bit-packing reduces memory footprint ~8x so all 46 12 MP test images stay
    resident across multi-experiment evaluation loops.

    Args:
        records: Split records returned by ``load_test_split_records``.
        metodos_v: Vegetation-mask methods ``V`` to pre-compute.
        params_hsv: Calibrated HSV threshold parameters.
        params_exg: Calibrated Excess Green (ExG) parameters.
        morph_params: Morphological post-processing parameters.
        cache_root: Root directory containing optional ``mascara_vegetacao_sam31``.
        split_name: Split subdirectory name.

    Returns:
        Dictionary mapping ``image_id`` to bit-packed GT masks and bbox metadata.

    [PT-BR] Pré-carrega e compacta em bits as máscaras padrão-ouro da cultura
    (``G_c``), instâncias individuais GT e máscaras de vegetação ``V`` + ``G_inv^V``.

    Parâmetros:
        records: Registros do split retornados por ``load_test_split_records``.
        metodos_v: Métodos de máscara de vegetação ``V`` a pré-computar.
        params_hsv: Parâmetros HSV calibrados.
        params_exg: Parâmetros ExG calibrados.
        morph_params: Parâmetros morfológicos.
        cache_root: Raiz de ``cache_predicoes/`` (para ``mascara_vegetacao_sam31``).
        split_name: Nome do split avaliado.

    Retorno:
        Dicionário mapeando ``image_id`` às máscaras compactadas e metadados de bbox.
    """
    morph_weed_only = mve.ParametrosMorfologia(
        kernel_formato=morph_params.kernel_formato,
        kernel_tamanho=morph_params.kernel_tamanho,
        abertura_iteracoes=morph_params.abertura_iteracoes,
        fechamento_iteracoes=morph_params.fechamento_iteracoes,
        area_minima_px=morph_params.area_minima_px,
        aplicar_em_cultura=False,
        aplicar_em_invasora=morph_params.aplicar_em_invasora,
    )

    gt_cache: Dict[str, dict] = {}
    for rec in records:
        img_id = rec["image_id"]
        h, w = int(rec["height"]), int(rec["width"])
        ann = cf.load_labelme_json(rec["json_path"])
        polys = cf.extract_polygons(ann, width=w, height=h, target_label="sunpatiens")

        gt_inst_masks: List[np.ndarray] = []
        gt_inst_boxes: List[Tuple[int, int, int, int]] = []
        gt_inst_areas: List[int] = []
        gold_crop = np.zeros((h, w), dtype=bool)

        for pts in polys:
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255)
            m_bool = m > 0
            area = int(np.count_nonzero(m_bool))
            if area <= 0:
                continue
            gold_crop |= m_bool
            gt_inst_masks.append(m_bool)
            gt_inst_boxes.append(mask_tight_bbox(m_bool))
            gt_inst_areas.append(area)

        img_bgr = cv2.imread(str(rec["jpg_path"]), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Falha ao ler imagem '{format_portable_path(rec['jpg_path'])}'.")

        v_packed: Dict[str, Tuple[np.ndarray, Tuple[int, int]]] = {}
        weed_gold_packed: Dict[str, Tuple[np.ndarray, Tuple[int, int]]] = {}

        for mv in metodos_v:
            ext_v = None
            if mv == "sam31_texto":
                v_sam_path = (
                    cache_root / "mascara_vegetacao_sam31" / split_name / f"{img_id}_V_sam31.png"
                )
                if not v_sam_path.is_file():
                    continue
                ext_v = cv2.imread(str(v_sam_path), cv2.IMREAD_GRAYSCALE) > 0

            v_mask = mve.computar_mascara_vegetacao(
                image_bgr=img_bgr,
                metodo=mv,
                params_hsv=params_hsv,
                params_exg=params_exg,
                mascara_externa=ext_v,
            )
            res_gold = mve.aplicar_exclusao_semantica(
                mascara_vegetacao=v_mask,
                mascara_cultura=gold_crop,
                metodo_v=mv,
                morph_params=morph_weed_only,
            )
            v_packed[mv] = pack_mask(res_gold.mascara_vegetacao)
            weed_gold_packed[mv] = pack_mask(res_gold.mascara_invasora)

        gt_cache[img_id] = {
            "record": rec,
            "height": h,
            "width": w,
            "gold_crop_packed": pack_mask(gold_crop),
            "gt_inst_packed": [pack_mask(m) for m in gt_inst_masks],
            "gt_inst_boxes": gt_inst_boxes,
            "gt_inst_areas": gt_inst_areas,
            "v_packed": v_packed,
            "weed_gold_packed": weed_gold_packed,
        }
    return gt_cache


def discover_experiments(
    cache_root: Path,
    selected_experiments: Optional[Sequence[str]] = None,
) -> List[dict]:
    """
    [EN] Discover completed experiment directories under ``cache_predicoes/`` via
    ``resumo_execucao.json``, skipping auxiliary directories such as
    ``mascara_vegetacao_sam31``.

    Args:
        cache_root: Root directory of prediction caches.
        selected_experiments: Optional allow-list of ``experimento_id`` values.

    Returns:
        Sorted list of dicts ``{"exp_dir": Path, "meta": dict}``.

    [PT-BR] Descobre experimentos salvos em ``cache_predicoes/`` via
    ``resumo_execucao.json`` (ignorando diretórios auxiliares como
    ``mascara_vegetacao_sam31``).

    Parâmetros:
        cache_root: Diretório raiz do cache de predições.
        selected_experiments: Lista opcional de ``experimento_id`` para filtragem.

    Retorno:
        Lista ordenada de dicionários ``{"exp_dir": Path, "meta": dict}``.
    """
    if not cache_root.is_dir():
        return []

    experiments: List[dict] = []
    filter_set = set(selected_experiments) if selected_experiments else None

    for sub in sorted(cache_root.iterdir()):
        if not sub.is_dir():
            continue
        resumo_path = sub / "resumo_execucao.json"
        if not resumo_path.is_file():
            continue
        with resumo_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)

        exp_id = str(meta.get("experimento_id", sub.name))
        if meta.get("regime") == "mascara_vegetacao_v_sam31":
            continue
        if filter_set is not None and exp_id not in filter_set:
            continue

        experiments.append({"exp_dir": sub, "meta": meta})
    return experiments


def load_image_prediction(
    exp_dir: Path,
    split_name: str,
    image_id: str,
    height: int,
    width: int,
    area_minima_px: int,
) -> Tuple[np.ndarray, List[dict], Optional[np.ndarray]]:
    """
    [EN] Load calibrated binary crop mask, candidate RLE instances, and optional
    probability map (for semantic models such as U-Net) from ``cache_predicoes/``.
    Falls back to 8-connected components when no instance JSON is present.

    Args:
        exp_dir: Path to the experiment cache directory.
        split_name: Split subdirectory (e.g., ``"teste_30"``).
        image_id: Image identifier stem.
        height: Expected mask height in pixels.
        width: Expected mask width in pixels.
        area_minima_px: Minimum pixel area for connected-component fallback.

    Returns:
        Tuple ``(pred_mask_bool, instances_sorted_desc, prob_map_or_none)``.

    [PT-BR] Carrega máscara binária calibrada, instâncias candidatas em RLE e mapa
    de probabilidade opcional (para modelos semânticos como U-Net) de
    ``cache_predicoes/``. Recorre a componentes conexos quando não há JSON.

    Parâmetros:
        exp_dir: Diretório do experimento em cache.
        split_name: Nome do split (ex.: ``"teste_30"``).
        image_id: Identificador único da imagem.
        height: Altura esperada em pixels.
        width: Largura esperada em pixels.
        area_minima_px: Área mínima para o fallback por componentes conexos.

    Retorno:
        Tupla ``(mascara_prevista_bool, instancias_ordenadas, mapa_prob_ou_none)``.
    """
    split_dir = exp_dir / split_name
    mask_path = split_dir / f"{image_id}_mask.png"
    inst_path = split_dir / f"{image_id}_instances.json"
    prob_path = split_dir / f"{image_id}_prob.png"

    if mask_path.is_file():
        m_u8 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if m_u8 is None:
            raise RuntimeError(f"Erro ao ler máscara '{format_portable_path(mask_path)}'.")
        if m_u8.shape[:2] != (height, width):
            m_u8 = cv2.resize(m_u8, (width, height), interpolation=cv2.INTER_NEAREST)
        pred_mask = m_u8 > 0
    else:
        pred_mask = np.zeros((height, width), dtype=bool)

    prob_map: Optional[np.ndarray] = None
    if prob_path.is_file():
        p_u8 = cv2.imread(str(prob_path), cv2.IMREAD_GRAYSCALE)
        if p_u8 is not None:
            if p_u8.shape[:2] != (height, width):
                p_u8 = cv2.resize(p_u8, (width, height), interpolation=cv2.INTER_LINEAR)
            prob_map = p_u8.astype(np.float32) / 255.0

    instances: List[dict] = []
    if inst_path.is_file():
        with inst_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        rle_order = str(payload.get("rle_order", "C"))
        for item in payload.get("instancias", []):
            rle = item.get("rle")
            if rle is None:
                continue
            m = decode_rle_mask(rle, default_order=rle_order)
            if m.shape[:2] != (height, width):
                m = cv2.resize(m.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
            area = int(np.count_nonzero(m))
            if area <= 0:
                continue
            instances.append(
                {
                    "score": float(item.get("score", 0.0)),
                    "mask": m,
                    "bbox": mask_tight_bbox(m),
                    "area": area,
                }
            )
    elif np.any(pred_mask):
        # Fallback por componentes conexos quando não há JSON de instâncias
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(
            pred_mask.astype(np.uint8), connectivity=8
        )
        for lbl in range(1, n_lbl):
            x, y, bw, bh, area = [int(v) for v in stats[lbl]]
            if area < max(1, area_minima_px):
                continue
            m = labels == lbl
            instances.append(
                {
                    "score": 1.0,
                    "mask": m,
                    "bbox": (x, y, x + bw, y + bh),
                    "area": area,
                }
            )

    instances.sort(key=lambda d: d["score"], reverse=True)
    return pred_mask, instances, prob_map


def prepare_audit_subset(
    records: Sequence[dict],
    gt_cache: Dict[str, dict],
    output_dir: Path,
    n_audit: int = 40,
    seed: int = 42,
) -> Path:
    """
    [EN] Sample a stratified subset of 30–50 images (default 40) from ``teste_30``
    and render visual inspection overlays plus a CSV manifest for manual weed-mask
    annotation used in the formal error decomposition (Equation 11).

    Args:
        records: Test-split records.
        gt_cache: Bit-packed ground-truth cache.
        output_dir: Target audit output directory (e.g., ``outputs/auditoria_manual``).
        n_audit: Requested subset size (clamped to ``[30, min(50, len(records))]``).
        seed: Deterministic RNG seed for stratified sampling.

    Returns:
        Path to the generated ``manifesto_auditoria.csv``.

    [PT-BR] Seleciona subconjunto estratificado de 30 a 50 imagens (padrão 40) em
    ``teste_30`` e gera painéis visuais e manifesto CSV para verificação manual
    das máscaras reais de invasoras (decomposição formal do erro).

    Parâmetros:
        records: Registros do split de teste.
        gt_cache: Cache compactado de ground-truth.
        output_dir: Diretório de saída da auditoria manual.
        n_audit: Tamanho desejado do subconjunto (limitado a 30–50).
        seed: Semente determinística para amostragem estratificada.

    Retorno:
        Caminho do arquivo ``manifesto_auditoria.csv`` gerado.
    """
    n_target = max(30, min(50, int(n_audit), len(records)))
    rng = np.random.default_rng(seed)

    by_cat: Dict[str, List[dict]] = {c: [] for c in CATEGORIES}
    for rec in records:
        if rec["categoria"] in by_cat:
            by_cat[rec["categoria"]].append(rec)

    per_cat = n_target // len(CATEGORIES)
    selected: List[dict] = []
    leftovers: List[dict] = []

    for cat in CATEGORIES:
        pool = sorted(by_cat[cat], key=lambda r: r["image_id"])
        perm = rng.permutation(len(pool)).tolist()
        take = min(per_cat, len(pool))
        for idx in perm[:take]:
            selected.append(pool[idx])
        for idx in perm[take:]:
            leftovers.append(pool[idx])

    if len(selected) < n_target and leftovers:
        leftovers.sort(key=lambda r: r["image_id"])
        need = n_target - len(selected)
        perm_rem = rng.permutation(len(leftovers)).tolist()
        for idx in perm_rem[:need]:
            selected.append(leftovers[idx])

    selected.sort(key=lambda r: r["image_id"])
    output_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = output_dir / "paineis_auditoria"
    masks_template_dir = output_dir / "mascaras_manuais_real"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    masks_template_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[dict] = []
    for rec in selected:
        img_id = rec["image_id"]
        entry = gt_cache[img_id]
        gold_crop = unpack_mask(entry["gold_crop_packed"])
        v_hsv = unpack_mask(entry["v_packed"]["hsv"])
        gold_weed = unpack_mask(entry["weed_gold_packed"]["hsv"])

        img_bgr = cv2.imread(str(rec["jpg_path"]), cv2.IMREAD_COLOR)
        if img_bgr is not None:
            overlay = img_bgr.copy()
            overlay[gold_crop] = (0.65 * overlay[gold_crop] + 0.35 * np.array([255, 160, 0])).astype(np.uint8)
            overlay[gold_weed] = (0.50 * overlay[gold_weed] + 0.50 * np.array([0, 0, 255])).astype(np.uint8)
            h, w = overlay.shape[:2]
            scale = min(1.0, 1200.0 / float(max(h, w)))
            if scale < 1.0:
                overlay = cv2.resize(
                    overlay,
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imwrite(str(overlays_dir / f"{img_id}_auditoria.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])

        manifest_rows.append(
            {
                "image_id": img_id,
                "categoria": rec["categoria"],
                "session_date": rec["session_date"],
                "width": rec["width"],
                "height": rec["height"],
                "area_v_hsv_pct": round(float(np.mean(v_hsv) * 100.0), 4),
                "area_invasora_hsv_pct": round(float(np.mean(gold_weed) * 100.0), 4),
                "arquivo_mascara_real_esperado": format_portable_path(
                    masks_template_dir / f"{img_id}_weed_real.png"
                ),
                "verificado_manual": 0,
                "observacoes": "",
            }
        )

    manifest_out = output_dir / "manifesto_auditoria.csv"
    with manifest_out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    return manifest_out


# =============================================================================
# [EN] Full Experiment Evaluation Pipeline | [PT-BR] Pipeline Completo de Avaliação
# =============================================================================
def evaluate_single_experiment(
    exp_entry: dict,
    gt_cache: Dict[str, dict],
    metodos_v: Sequence[str],
    iou_thresholds: Sequence[float],
    conf_thresholds: Sequence[float],
    boundary_tol_px: int,
    morph_params: mve.ParametrosMorfologia,
    split_name: str,
    audit_masks_dir: Optional[Path] = None,
    proxy_audit_v: bool = False,
) -> Dict[str, Any]:
    """
    [EN] Fully evaluate one cached experiment across all images and vegetation masks ``V``.
    Computes: (1) pixel-level and boundary crop metrics, (2) COCO-style instance AP
    and operating-point PRF/count errors, (3) semantic weed exclusion and leakage
    ``L_{c->w}``, (4) optional formal error decomposition against ``G_real``,
    (5) global and Group D ``F1(IoU)`` curves, and (6) confidence-threshold
    trade-off sweep reusing unchanged masks to avoid redundant morphological ops.

    Args:
        exp_entry: Experiment entry dict with ``exp_dir`` and ``meta``.
        gt_cache: Bit-packed ground-truth cache.
        metodos_v: Vegetation-mask methods ``V`` to evaluate.
        iou_thresholds: IoU thresholds for instance matching and AP50:95.
        conf_thresholds: Confidence thresholds for trade-off sweep.
        boundary_tol_px: Pixel tolerance for Boundary F-score.
        morph_params: Morphological post-processing parameters.
        split_name: Split subdirectory (e.g., ``"teste_30"``).
        audit_masks_dir: Optional directory containing manual ``G_real`` masks.
        proxy_audit_v: If ``True``, compute explicit non-manual HSV∩ExG proxy.

    Returns:
        Dictionary of row lists keyed by ``per_image``, ``per_experiment``,
        ``group_d``, ``f1_iou_curve``, ``tradeoff_curve``, and ``error_decomposition``.

    [PT-BR] Avalia integralmente um experimento salvo em ``cache_predicoes/``,
    cobrindo métricas pixel/borda/instância da cultura, exclusão semântica e
    vazamento ``L_{c->w}``, decomposição opcional do erro, curvas ``F1(IoU)``
    (global e Grupo D) e varredura de trade-off por limiar de confiança.

    Parâmetros:
        exp_entry: Dicionário do experimento contendo ``exp_dir`` e ``meta``.
        gt_cache: Cache compactado de máscaras padrão-ouro.
        metodos_v: Métodos de máscara de vegetação ``V``.
        iou_thresholds: Limiares de IoU para pareamento e AP50:95.
        conf_thresholds: Limiares de confiança da varredura de trade-off.
        boundary_tol_px: Tolerância de borda para Boundary F-score.
        morph_params: Parâmetros morfológicos.
        split_name: Nome do split avaliado.
        audit_masks_dir: Diretório opcional de máscaras manuais ``G_real``.
        proxy_audit_v: Se ``True``, usa proxy explícito não manual (HSV & ExG).

    Retorno:
        Dicionário com listas de linhas para ``per_image``, ``per_experiment``,
        ``group_d``, ``f1_iou_curve``, ``tradeoff_curve`` e ``error_decomposition``.
    """
    meta = exp_entry["meta"]
    exp_dir = exp_entry["exp_dir"]
    exp_id = str(meta.get("experimento_id", exp_dir.name))
    limiar_cal = float(meta.get("limiar_calibrado", 0.30))

    per_image_rows: List[dict] = []
    decomp_rows: List[dict] = []

    # Acumuladores por método V e por categoria para AP global e curva F1(IoU)
    all_inst_scores: List[float] = []
    all_inst_cats: List[str] = []
    all_inst_tp_by_thr: Dict[float, List[int]] = {t: [] for t in iou_thresholds}
    op_tp_by_thr: Dict[float, Dict[str, int]] = {
        t: {c: 0 for c in (*CATEGORIES, "global")} for t in iou_thresholds
    }
    op_n_pred: Dict[str, int] = {c: 0 for c in (*CATEGORIES, "global")}
    op_n_gt: Dict[str, int] = {c: 0 for c in (*CATEGORIES, "global")}

    # Acumuladores da curva de trade-off por limiar de confiança (por metodo_v)
    sweep_acc: Dict[str, Dict[float, Dict[str, float]]] = {}
    for mv in metodos_v:
        sweep_acc[mv] = {
            c_thr: {
                "tp_crop": 0.0,
                "fp_crop": 0.0,
                "fn_crop": 0.0,
                "tp_weed": 0.0,
                "fp_weed": 0.0,
                "fn_weed": 0.0,
                "leak_green_num": 0.0,
                "leak_green_den": 0.0,
                "inst_tp_50": 0.0,
                "inst_pred_50": 0.0,
                "inst_gt_50": 0.0,
            }
            for c_thr in conf_thresholds
        }

    morph_weed_only = mve.ParametrosMorfologia(
        kernel_formato=morph_params.kernel_formato,
        kernel_tamanho=morph_params.kernel_tamanho,
        abertura_iteracoes=morph_params.abertura_iteracoes,
        fechamento_iteracoes=morph_params.fechamento_iteracoes,
        area_minima_px=morph_params.area_minima_px,
        aplicar_em_cultura=False,
        aplicar_em_invasora=morph_params.aplicar_em_invasora,
    )

    for img_id, entry in gt_cache.items():
        rec = entry["record"]
        cat = rec["categoria"]
        h, w = entry["height"], entry["width"]
        gold_crop = unpack_mask(entry["gold_crop_packed"])
        gt_masks = [unpack_mask(pm) for pm in entry["gt_inst_packed"]]
        gt_boxes = entry["gt_inst_boxes"]
        gt_areas = entry["gt_inst_areas"]
        n_gt = len(gt_masks)

        pred_mask, instances, prob_map = load_image_prediction(
            exp_dir=exp_dir,
            split_name=split_name,
            image_id=img_id,
            height=h,
            width=w,
            area_minima_px=morph_params.area_minima_px,
        )

        # 1. Métricas pixel-a-pixel e contorno da cultura (independentes de V)
        crop_px = compute_crop_pixel_metrics(pred_mask, gold_crop)
        bf_metrics = compute_boundary_fscore(pred_mask, gold_crop, tolerance_px=boundary_tol_px)

        # 2. Pareamento de instâncias (todas as instâncias >= score_floor para AP, e >= limiar_cal para operação)
        pred_masks = [d["mask"] for d in instances]
        pred_boxes = [d["bbox"] for d in instances]
        pred_areas = [d["area"] for d in instances]
        pred_scores = np.asarray([d["score"] for d in instances], dtype=np.float64)

        iou_mat_all = compute_instance_iou_matrix(
            pred_masks, pred_boxes, pred_areas, gt_masks, gt_boxes, gt_areas
        )
        matches_all = match_predictions_greedy(iou_mat_all, iou_thresholds)
        for i in range(len(instances)):
            all_inst_scores.append(float(pred_scores[i]))
            all_inst_cats.append(cat)
            for t in iou_thresholds:
                all_inst_tp_by_thr[t].append(int(matches_all[t][i]))

        # Subconjunto no ponto de operação (score >= limiar_calibrado)
        op_indices = [i for i, sc in enumerate(pred_scores) if sc >= limiar_cal]
        n_pred_op = len(op_indices)
        iou_mat_op = iou_mat_all[op_indices, :] if op_indices else np.zeros((0, n_gt), dtype=np.float64)
        matches_op = match_predictions_greedy(iou_mat_op, iou_thresholds)

        op_n_pred[cat] += n_pred_op
        op_n_pred["global"] += n_pred_op
        op_n_gt[cat] += n_gt
        op_n_gt["global"] += n_gt
        for t in iou_thresholds:
            tp_cnt = int(np.sum(matches_op[t]))
            op_tp_by_thr[t][cat] += tp_cnt
            op_tp_by_thr[t]["global"] += tp_cnt

        tp_50 = int(np.sum(matches_op[0.50])) if 0.50 in matches_op else 0
        prec_inst_50, rec_inst_50, f1_inst_50 = compute_operating_prf(tp_50, n_pred_op, n_gt)
        ap50_img = compute_coco_ap_101(pred_scores, matches_all[0.50], n_gt) if n_gt > 0 else float("nan")
        ap50_95_img = (
            float(np.nanmean([compute_coco_ap_101(pred_scores, matches_all[t], n_gt) for t in iou_thresholds]))
            if n_gt > 0
            else float("nan")
        )

        erro_contagem = int(n_pred_op - n_gt)
        erro_abs_contagem = int(abs(erro_contagem))
        erro_rel_contagem = float(erro_abs_contagem) / float(max(1, n_gt))

        # Mapa max-score por pixel para varredura ultra-rápida da curva de trade-off
        if prob_map is not None:
            max_score_map = prob_map
        else:
            max_score_map = np.zeros((h, w), dtype=np.float32)
            for idx_inst, d in enumerate(instances):
                sc_val = float(d["score"])
                if sc_val > 0.0:
                    x0, y0, x1, y1 = d["bbox"]
                    sub_m = d["mask"][y0:y1, x0:x1]
                    sub_s = max_score_map[y0:y1, x0:x1]
                    np.maximum(sub_s, np.where(sub_m, sc_val, 0.0), out=sub_s)

        # 3. Métricas de exclusão semântica para cada método V disponível
        v_data: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
        for mv in metodos_v:
            if mv not in entry["v_packed"]:
                continue
            v_mask = unpack_mask(entry["v_packed"][mv])
            gold_weed = unpack_mask(entry["weed_gold_packed"][mv])
            weed_res = compute_weed_exclusion_metrics(
                v_mask=v_mask,
                pred_crop_mask=pred_mask,
                gold_crop_mask=gold_crop,
                gold_weed_mask=gold_weed,
                morph_params=morph_params,
                metodo_v=mv,
            )

            per_image_rows.append(
                {
                    "experimento_id": exp_id,
                    "grupo": meta.get("grupo", ""),
                    "modelo": meta.get("modelo", ""),
                    "variante": meta.get("variante", ""),
                    "regime": meta.get("regime", ""),
                    "k": "" if meta.get("k") is None else meta.get("k"),
                    "seed": meta.get("seed", ""),
                    "prompt": meta.get("prompt", ""),
                    "metodo_v": mv,
                    "image_id": img_id,
                    "categoria": cat,
                    "session_date": rec.get("session_date", ""),
                    "limiar_calibrado": limiar_cal,
                    "iou_cultura": round(crop_px["iou_cultura"], 6),
                    "miou_binario": round(crop_px["miou_binario"], 6),
                    "dice_cultura": round(crop_px["dice_cultura"], 6),
                    "precisao_pixel_cultura": round(crop_px["precisao_pixel_cultura"], 6),
                    "recall_pixel_cultura": round(crop_px["recall_pixel_cultura"], 6),
                    "precisao_inst_50": round(prec_inst_50, 6),
                    "recall_inst_50": round(rec_inst_50, 6),
                    "f1_inst_50": round(f1_inst_50, 6),
                    "ap50_img": round(ap50_img, 6) if not math.isnan(ap50_img) else "",
                    "ap50_95_img": round(ap50_95_img, 6) if not math.isnan(ap50_95_img) else "",
                    "boundary_f1": round(bf_metrics["boundary_f1"], 6),
                    "boundary_precision": round(bf_metrics["boundary_precision"], 6),
                    "boundary_recall": round(bf_metrics["boundary_recall"], 6),
                    "contagem_gt": n_gt,
                    "contagem_pred": n_pred_op,
                    "erro_contagem": erro_contagem,
                    "erro_abs_contagem": erro_abs_contagem,
                    "erro_rel_contagem": round(erro_rel_contagem, 6),
                    "vazamento_cultura_invasora": round(weed_res["vazamento_cultura_invasora"], 6),
                    "vazamento_sobre_cultura_total": round(weed_res["vazamento_sobre_cultura_total"], 6),
                    "iou_invasora_substituto": round(weed_res["iou_invasora_substituto"], 6),
                    "dice_invasora_substituto": round(weed_res["dice_invasora_substituto"], 6),
                    "precisao_invasora_substituta": round(weed_res["precisao_invasora_substituta"], 6),
                    "recall_invasora_substituto": round(weed_res["recall_invasora_substituto"], 6),
                    "area_invasora_gold_pct": round(weed_res["area_invasora_gold_pct"], 4),
                    "area_invasora_pred_pct": round(weed_res["area_invasora_pred_pct"], 4),
                    "erro_area_invasora_pct": round(weed_res["erro_area_invasora_pct"], 4),
                    "erro_abs_area_invasora_pct": round(weed_res["erro_abs_area_invasora_pct"], 4),
                    "erro_rel_area_invasora": round(weed_res["erro_rel_area_invasora"], 6),
                }
            )

            # Decomposição formal do erro se máscara manual real estiver disponível
            real_weed_mask: Optional[np.ndarray] = None
            is_proxy = False
            if audit_masks_dir is not None and audit_masks_dir.is_dir():
                for cand_name in (f"{img_id}_weed_real.png", f"{img_id}.png"):
                    cand_p = audit_masks_dir / cand_name
                    if cand_p.is_file():
                        rm = cv2.imread(str(cand_p), cv2.IMREAD_GRAYSCALE) > 0
                        if rm.shape[:2] != (h, w):
                            rm = cv2.resize(rm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                        real_weed_mask = rm
                        break
            elif proxy_audit_v and mv == "hsv" and "exg" in entry["weed_gold_packed"]:
                real_weed_mask = unpack_mask(entry["weed_gold_packed"]["hsv"]) & unpack_mask(
                    entry["weed_gold_packed"]["exg"]
                )
                is_proxy = True

            if real_weed_mask is not None:
                dec = compute_formal_error_decomposition(
                    v_mask=v_mask,
                    pred_crop_mask=pred_mask,
                    gold_crop_mask=gold_crop,
                    pred_weed_mask=weed_res["pred_weed_mask"],
                    gold_weed_mask=gold_weed,
                    real_weed_mask=real_weed_mask,
                )
                decomp_rows.append(
                    {
                        "experimento_id": exp_id,
                        "modelo": meta.get("modelo", ""),
                        "regime": meta.get("regime", ""),
                        "k": "" if meta.get("k") is None else meta.get("k"),
                        "seed": meta.get("seed", ""),
                        "metodo_v": mv,
                        "image_id": img_id,
                        "categoria": cat,
                        "is_proxy_nao_manual": is_proxy,
                        **{k: round(v, 8) for k, v in dec.items()},
                    }
                )

            green_crop_gold = v_mask & gold_crop
            n_gcg = float(np.count_nonzero(green_crop_gold))
            v_data[mv] = (v_mask, gold_weed, green_crop_gold, n_gcg)

        # Varredura de trade-off mantendo apenas 1 c_mask por vez em RAM
        sorted_confs = sorted(float(c) for c in conf_thresholds)
        n_gold_crop = float(np.count_nonzero(gold_crop))
        max_prob_val = float(np.max(max_score_map)) if max_score_map.size > 0 else 0.0
        prev_sel_tuple: Optional[Tuple[int, ...]] = None
        prev_c_mask: Optional[np.ndarray] = None
        prev_crop_vals: Tuple[float, float, float, float, float] = (0.0, 0.0, n_gold_crop, 0.0, 0.0)
        prev_weed_by_mv: Dict[str, Tuple[float, float, float, float]] = {}

        for c_thr in sorted_confs:
            sel_idx = [i for i, sc in enumerate(pred_scores) if sc >= c_thr]
            sel_tuple = tuple(sel_idx)
            same_sel = prob_map is None and prev_sel_tuple is not None and sel_tuple == prev_sel_tuple
            if same_sel and prev_c_mask is not None:
                tp_crop, fp_crop, fn_crop, inst_tp_50, inst_pred_50 = prev_crop_vals
                for mv, (_, _, _, n_gcg) in v_data.items():
                    tp_weed, fp_weed, fn_weed, leak_num = prev_weed_by_mv[mv]
                    acc = sweep_acc[mv][c_thr]
                    acc["tp_crop"] += tp_crop
                    acc["fp_crop"] += fp_crop
                    acc["fn_crop"] += fn_crop
                    acc["tp_weed"] += tp_weed
                    acc["fp_weed"] += fp_weed
                    acc["fn_weed"] += fn_weed
                    acc["leak_green_num"] += leak_num
                    acc["leak_green_den"] += n_gcg
                    acc["inst_tp_50"] += inst_tp_50
                    acc["inst_pred_50"] += inst_pred_50
                    acc["inst_gt_50"] += float(n_gt)
                continue

            if max_prob_val < c_thr:
                c_mask = np.zeros((h, w), dtype=bool)
                tp_crop = 0.0
                fp_crop = 0.0
                fn_crop = n_gold_crop
            else:
                c_mask = max_score_map >= c_thr
                if morph_params.aplicar_em_cultura and np.any(c_mask):
                    c_mask = mve.pos_processar_mascara(c_mask, morph_params)
                tp_crop = float(np.count_nonzero(c_mask & gold_crop))
                fp_crop = float(np.count_nonzero(c_mask & (~gold_crop)))
                fn_crop = n_gold_crop - tp_crop

            if sel_idx:
                if same_sel:
                    inst_tp_50 = prev_crop_vals[3]
                else:
                    m_sub = match_predictions_greedy(iou_mat_all[sel_idx, :], (0.50,))
                    inst_tp_50 = float(np.sum(m_sub[0.50]))
            else:
                inst_tp_50 = 0.0
            inst_pred_50 = float(len(sel_idx))

            mask_unchanged = prev_c_mask is not None and np.array_equal(c_mask, prev_c_mask)
            for mv, (v_mask, gold_weed, green_crop_gold, n_gcg) in v_data.items():
                if mask_unchanged and mv in prev_weed_by_mv:
                    tp_weed, fp_weed, fn_weed, leak_num = prev_weed_by_mv[mv]
                else:
                    w_res = mve.aplicar_exclusao_semantica(
                        mascara_vegetacao=v_mask,
                        mascara_cultura=c_mask,
                        metodo_v=mv,
                        morph_params=morph_weed_only,
                    )
                    w_pred = w_res.mascara_invasora
                    tp_weed = float(np.count_nonzero(w_pred & gold_weed))
                    fp_weed = float(np.count_nonzero(w_pred & (~gold_weed)))
                    fn_weed = float(np.count_nonzero((~w_pred) & gold_weed))
                    leak_num = float(np.count_nonzero(w_pred & green_crop_gold))
                    prev_weed_by_mv[mv] = (tp_weed, fp_weed, fn_weed, leak_num)

                acc = sweep_acc[mv][c_thr]
                acc["tp_crop"] += tp_crop
                acc["fp_crop"] += fp_crop
                acc["fn_crop"] += fn_crop
                acc["tp_weed"] += tp_weed
                acc["fp_weed"] += fp_weed
                acc["fn_weed"] += fn_weed
                acc["leak_green_num"] += leak_num
                acc["leak_green_den"] += n_gcg
                acc["inst_tp_50"] += inst_tp_50
                acc["inst_pred_50"] += inst_pred_50
                acc["inst_gt_50"] += float(n_gt)

            prev_sel_tuple = sel_tuple
            prev_c_mask = c_mask
            prev_crop_vals = (tp_crop, fp_crop, fn_crop, inst_tp_50, inst_pred_50)

    # 4. Curva F1 x IoU (global e por categoria) + AP50 e AP50:95
    f1_iou_rows: List[dict] = []
    scores_arr = np.asarray(all_inst_scores, dtype=np.float64)
    cats_arr = np.asarray(all_inst_cats)

    ap_by_scope: Dict[str, Dict[str, float]] = {}
    for scope in ("global", *CATEGORIES):
        if scope == "global":
            mask_scope = np.ones(scores_arr.shape[0], dtype=bool)
            n_gt_scope = op_n_gt["global"]
        else:
            mask_scope = cats_arr == scope
            n_gt_scope = op_n_gt[scope]

        sc_sub = scores_arr[mask_scope]
        ap_per_thr: List[float] = []
        for t in iou_thresholds:
            tp_sub = np.asarray(all_inst_tp_by_thr[t], dtype=np.int32)[mask_scope]
            ap_val = compute_coco_ap_101(sc_sub, tp_sub, n_gt_scope)
            ap_per_thr.append(ap_val)

            prec_op, rec_op, f1_op = compute_operating_prf(
                op_tp_by_thr[t][scope], op_n_pred[scope], n_gt_scope
            )
            f1_iou_rows.append(
                {
                    "experimento_id": exp_id,
                    "grupo": meta.get("grupo", ""),
                    "modelo": meta.get("modelo", ""),
                    "variante": meta.get("variante", ""),
                    "regime": meta.get("regime", ""),
                    "k": "" if meta.get("k") is None else meta.get("k"),
                    "seed": meta.get("seed", ""),
                    "prompt": meta.get("prompt", ""),
                    "escopo": scope,
                    "iou_threshold": float(t),
                    "tp_inst": op_tp_by_thr[t][scope],
                    "n_pred_inst": op_n_pred[scope],
                    "n_gt_inst": n_gt_scope,
                    "precisao_inst": round(prec_op, 6),
                    "recall_inst": round(rec_op, 6),
                    "f1_inst": round(f1_op, 6),
                    "ap_iou": round(ap_val, 6) if not math.isnan(ap_val) else "",
                }
            )

        ap50 = ap_per_thr[0] if ap_per_thr else float("nan")
        idx75 = iou_thresholds.index(0.75) if 0.75 in iou_thresholds else min(5, len(ap_per_thr) - 1)
        ap75 = ap_per_thr[idx75] if ap_per_thr else float("nan")
        ap50_95 = float(np.nanmean(ap_per_thr)) if ap_per_thr else float("nan")
        ap_by_scope[scope] = {"ap50": ap50, "ap75": ap75, "ap50_95": ap50_95}

    # 5. Agregação por experimento e por categoria (Grupo D)
    exp_summary_rows: List[dict] = []
    group_d_rows: List[dict] = []
    metric_keys_mean = (
        "iou_cultura",
        "miou_binario",
        "dice_cultura",
        "precisao_pixel_cultura",
        "recall_pixel_cultura",
        "precisao_inst_50",
        "recall_inst_50",
        "f1_inst_50",
        "boundary_f1",
        "vazamento_cultura_invasora",
        "vazamento_sobre_cultura_total",
        "iou_invasora_substituto",
        "dice_invasora_substituto",
        "precisao_invasora_substituta",
        "recall_invasora_substituto",
        "area_invasora_gold_pct",
        "area_invasora_pred_pct",
        "erro_area_invasora_pct",
        "erro_abs_area_invasora_pct",
        "erro_rel_area_invasora",
    )

    for mv in metodos_v:
        rows_mv = [r for r in per_image_rows if r["metodo_v"] == mv]
        if not rows_mv:
            continue
        for scope in ("global", *CATEGORIES):
            sub_rows = rows_mv if scope == "global" else [r for r in rows_mv if r["categoria"] == scope]
            if not sub_rows:
                continue
            agg: Dict[str, Any] = {
                "experimento_id": exp_id,
                "grupo": meta.get("grupo", ""),
                "modelo": meta.get("modelo", ""),
                "variante": meta.get("variante", ""),
                "regime": meta.get("regime", ""),
                "k": "" if meta.get("k") is None else meta.get("k"),
                "seed": meta.get("seed", ""),
                "prompt": meta.get("prompt", ""),
                "metodo_v": mv,
                "categoria": scope,
                "n_imagens": len(sub_rows),
                "limiar_calibrado": limiar_cal,
                "ap50": round(ap_by_scope[scope]["ap50"], 6)
                if not math.isnan(ap_by_scope[scope]["ap50"])
                else "",
                "ap75": round(ap_by_scope[scope]["ap75"], 6)
                if not math.isnan(ap_by_scope[scope]["ap75"])
                else "",
                "ap50_95": round(ap_by_scope[scope]["ap50_95"], 6)
                if not math.isnan(ap_by_scope[scope]["ap50_95"])
                else "",
            }
            for mk in metric_keys_mean:
                vals = [float(r[mk]) for r in sub_rows]
                agg[mk] = round(float(np.mean(vals)), 6)

            cnt_errs = np.asarray([float(r["erro_contagem"]) for r in sub_rows], dtype=np.float64)
            cnt_abs = np.abs(cnt_errs)
            cnt_rel = np.asarray([float(r["erro_rel_contagem"]) for r in sub_rows], dtype=np.float64)
            agg["mae_contagem"] = round(float(np.mean(cnt_abs)), 6)
            agg["rmse_contagem"] = round(float(np.sqrt(np.mean(cnt_errs ** 2))), 6)
            agg["vies_contagem"] = round(float(np.mean(cnt_errs)), 6)
            agg["mape_contagem"] = round(float(np.mean(cnt_rel)), 6)

            agg["latencia_media_ms"] = meta.get("latencia_media_ms", "")
            agg["latencia_dp_ms"] = meta.get("latencia_dp_ms", "")
            agg["vram_pico_mb"] = meta.get("vram_pico_mb", "")
            agg["tempo_treino_s"] = meta.get("tempo_treino_s", "")

            if scope == "global":
                exp_summary_rows.append(agg)
            else:
                group_d_rows.append(agg)

    # 6. Curva de trade-off Recall_cultura x Precisão_invasora
    tradeoff_rows: List[dict] = []
    for mv in metodos_v:
        for c_thr in conf_thresholds:
            acc = sweep_acc[mv][c_thr]
            tp_c, fp_c, fn_c = acc["tp_crop"], acc["fp_crop"], acc["fn_crop"]
            tp_w, fp_w, fn_w = acc["tp_weed"], acc["fp_weed"], acc["fn_weed"]
            prec_c = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0 else 1.0
            rec_c = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0 else 1.0
            f1_c = (2.0 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0
            prec_w = tp_w / (tp_w + fp_w) if (tp_w + fp_w) > 0 else 1.0
            rec_w = tp_w / (tp_w + fn_w) if (tp_w + fn_w) > 0 else 1.0
            iou_w = tp_w / (tp_w + fp_w + fn_w) if (tp_w + fp_w + fn_w) > 0 else 1.0
            dice_w = (2.0 * tp_w) / (2.0 * tp_w + fp_w + fn_w) if (2.0 * tp_w + fp_w + fn_w) > 0 else 1.0
            leak = (
                acc["leak_green_num"] / acc["leak_green_den"]
                if acc["leak_green_den"] > 0
                else 0.0
            )
            inst_rec = (
                acc["inst_tp_50"] / acc["inst_gt_50"]
                if acc["inst_gt_50"] > 0
                else 1.0
            )
            inst_prec = (
                acc["inst_tp_50"] / acc["inst_pred_50"]
                if acc["inst_pred_50"] > 0
                else 1.0
            )
            tradeoff_rows.append(
                {
                    "experimento_id": exp_id,
                    "grupo": meta.get("grupo", ""),
                    "modelo": meta.get("modelo", ""),
                    "variante": meta.get("variante", ""),
                    "regime": meta.get("regime", ""),
                    "k": "" if meta.get("k") is None else meta.get("k"),
                    "seed": meta.get("seed", ""),
                    "prompt": meta.get("prompt", ""),
                    "metodo_v": mv,
                    "conf_threshold": float(c_thr),
                    "recall_pixel_cultura": round(rec_c, 6),
                    "precisao_pixel_cultura": round(prec_c, 6),
                    "f1_pixel_cultura": round(f1_c, 6),
                    "recall_inst_50": round(inst_rec, 6),
                    "precisao_inst_50": round(inst_prec, 6),
                    "precisao_invasora_substituta": round(prec_w, 6),
                    "recall_invasora_substituto": round(rec_w, 6),
                    "iou_invasora_substituto": round(iou_w, 6),
                    "dice_invasora_substituto": round(dice_w, 6),
                    "vazamento_cultura_invasora": round(leak, 6),
                }
            )

    return {
        "per_image": per_image_rows,
        "per_experiment": exp_summary_rows,
        "group_d": group_d_rows,
        "f1_iou_curve": f1_iou_rows,
        "tradeoff_curve": tradeoff_rows,
        "error_decomposition": decomp_rows,
    }


# =============================================================================
# [EN] I/O, CLI & Multiprocessing Workers | [PT-BR] E/S, CLI e Workers Paralelos
# =============================================================================
def write_csv_rows(rows: Sequence[dict], output_path: Path) -> None:
    """
    [EN] Write a sequence of dicts to UTF-8 BOM CSV (Excel-safe); skip if empty.

    Args:
        rows: List of dictionaries sharing identical column keys.
        output_path: Destination CSV file path (parent dirs created if needed).

    [PT-BR] Grava lista de dicionários em CSV UTF-8 BOM (compatível com Excel)
    se não estiver vazia.

    Parâmetros:
        rows: Lista de dicionários com chaves idênticas.
        output_path: Caminho de saída do arquivo CSV.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """
    [EN] Parse command-line arguments for quantitative evaluation and manual audit.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Populated ``argparse.Namespace``.

    [PT-BR] Analisa argumentos CLI da avaliação quantitativa e auditoria manual.

    Parâmetros:
        argv: Lista opcional de argumentos (padrão: ``sys.argv[1:]``).

    Retorno:
        Objeto ``argparse.Namespace`` preenchido.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Avaliação completa de segmentação da cultura SunPatiens e exclusão "
            "semântica de plantas invasoras (M_invasora = V - M_cultura)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Caminho relativo para config_experimento.yaml.",
    )
    parser.add_argument(
        "--split",
        choices=("teste_30", "val_calibracao"),
        default="teste_30",
        help="Subconjunto de avaliação (padrão: teste_30).",
    )
    parser.add_argument(
        "--metodos-v",
        nargs="+",
        choices=("hsv", "exg", "hsv_and_exg", "hsv_or_exg", "sam31_texto"),
        default=["hsv", "exg"],
        help="Métodos de máscara de vegetação V a avaliar (padrão: hsv exg).",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help="Lista opcional de experimento_id para filtrar a avaliação.",
    )
    parser.add_argument(
        "--calibration-json",
        type=Path,
        default=None,
        help="JSON de parâmetros V calibrados em val_calibracao.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Diretório de saída dos CSVs/JSONs de métricas (padrão: outputs/).",
    )
    parser.add_argument(
        "--boundary-tol-px",
        type=int,
        default=None,
        help="Tolerância de borda em pixels para Boundary F-score.",
    )
    parser.add_argument(
        "--preparar-auditoria",
        action="store_true",
        help="Gera subconjunto estratificado (30-50 imagens) e painéis para verificação manual.",
    )
    parser.add_argument(
        "--n-auditoria",
        type=int,
        default=None,
        help="Tamanho do subconjunto estratificado de auditoria manual (30 a 50).",
    )
    parser.add_argument(
        "--audit-masks-dir",
        type=Path,
        default=None,
        help="Diretório contendo máscaras manuais verificadas (<image_id>_weed_real.png).",
    )
    parser.add_argument(
        "--proxy-auditoria-v",
        action="store_true",
        help="Calcula decomposição de erro com proxy explícito (não manual).",
    )
    parser.add_argument(
        "--somente-decomposicao",
        action="store_true",
        help="Executa somente a auditoria manual (decomposicao_erro.csv e validacao_v_auditoria_manual.csv) nas imagens auditadas.",
    )
    return parser.parse_args(argv)


def _run_decomp_worker(exp_entry: dict) -> List[dict]:
    """
    [EN] Worker wrapper invoking ``evaluate_single_experiment_decomposition`` using
    module-level context initialized in ``_EVAL_WORKER_CTX``.

    Args:
        exp_entry: Experiment entry dictionary.

    Returns:
        Error-decomposition row list for the experiment.

    [PT-BR] Wrapper de worker que executa ``evaluate_single_experiment_decomposition``
    usando o contexto compartilhado ``_EVAL_WORKER_CTX``.

    Parâmetros:
        exp_entry: Dicionário do experimento.

    Retorno:
        Lista de linhas da decomposição de erro do experimento.
    """
    return evaluate_single_experiment_decomposition(
        exp_entry=exp_entry,
        gt_cache=_EVAL_WORKER_CTX["gt_cache"],
        metodos_v=_EVAL_WORKER_CTX["metodos_v"],
        morph_params=_EVAL_WORKER_CTX["morph_params"],
        split_name=_EVAL_WORKER_CTX["split_name"],
        audit_masks_dir=_EVAL_WORKER_CTX["audit_masks_dir"],
    )


# [EN] Process-pool global context to avoid re-pickling large bit-packed GT caches per task
# [PT-BR] Contexto global do pool de processos para evitar re-serializar o cache GT por tarefa
_EVAL_WORKER_CTX: Dict[str, Any] = {}


def _init_eval_worker(
    gt_cache: Dict[str, dict],
    metodos_v: Sequence[str],
    iou_thresholds: Sequence[float],
    conf_thresholds: Sequence[float],
    boundary_tol_px: int,
    morph_params: mve.ParametrosMorfologia,
    split_name: str,
    audit_masks_dir: Optional[Path],
    proxy_audit_v: bool,
) -> None:
    """
    [EN] Initialize ``_EVAL_WORKER_CTX`` once per worker process in ``ProcessPoolExecutor``.

    Args:
        gt_cache: Bit-packed ground-truth cache.
        metodos_v: Vegetation-mask methods ``V``.
        iou_thresholds: IoU threshold sequence.
        conf_thresholds: Confidence sweep thresholds.
        boundary_tol_px: Boundary F-score tolerance in pixels.
        morph_params: Morphological post-processing parameters.
        split_name: Split subdirectory name.
        audit_masks_dir: Optional manual audit masks directory.
        proxy_audit_v: Whether to compute non-manual HSV∩ExG proxy.

    [PT-BR] Inicializa ``_EVAL_WORKER_CTX`` uma única vez por processo worker no
    ``ProcessPoolExecutor``.

    Parâmetros:
        gt_cache: Cache compactado de ground-truth.
        metodos_v: Métodos de máscara de vegetação ``V``.
        iou_thresholds: Sequência de limiares de IoU.
        conf_thresholds: Limiares de confiança da varredura.
        boundary_tol_px: Tolerância de borda em pixels.
        morph_params: Parâmetros morfológicos.
        split_name: Nome do split avaliado.
        audit_masks_dir: Diretório opcional de máscaras manuais.
        proxy_audit_v: Indica uso de proxy não manual HSV & ExG.
    """
    _EVAL_WORKER_CTX.clear()
    _EVAL_WORKER_CTX.update(
        {
            "gt_cache": gt_cache,
            "metodos_v": metodos_v,
            "iou_thresholds": iou_thresholds,
            "conf_thresholds": conf_thresholds,
            "boundary_tol_px": boundary_tol_px,
            "morph_params": morph_params,
            "split_name": split_name,
            "audit_masks_dir": audit_masks_dir,
            "proxy_audit_v": proxy_audit_v,
        }
    )


def _run_eval_worker(exp_entry: dict) -> Dict[str, Any]:
    """
    [EN] Worker wrapper calling ``evaluate_single_experiment`` with ``_EVAL_WORKER_CTX``.

    Args:
        exp_entry: Experiment entry dictionary.

    Returns:
        Full evaluation result dictionary for the experiment.

    [PT-BR] Wrapper de worker que chama ``evaluate_single_experiment`` usando o
    contexto compartilhado ``_EVAL_WORKER_CTX``.

    Parâmetros:
        exp_entry: Dicionário do experimento.

    Retorno:
        Dicionário completo de resultados da avaliação do experimento.
    """
    return evaluate_single_experiment(
        exp_entry=exp_entry,
        gt_cache=_EVAL_WORKER_CTX["gt_cache"],
        metodos_v=_EVAL_WORKER_CTX["metodos_v"],
        iou_thresholds=_EVAL_WORKER_CTX["iou_thresholds"],
        conf_thresholds=_EVAL_WORKER_CTX["conf_thresholds"],
        boundary_tol_px=_EVAL_WORKER_CTX["boundary_tol_px"],
        morph_params=_EVAL_WORKER_CTX["morph_params"],
        split_name=_EVAL_WORKER_CTX["split_name"],
        audit_masks_dir=_EVAL_WORKER_CTX["audit_masks_dir"],
        proxy_audit_v=_EVAL_WORKER_CTX["proxy_audit_v"],
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    [EN] CLI entry point orchestrating configuration loading, GT caching,
    optional manual-audit preparation or decomposition-only mode, resumable
    multi-process experiment evaluation (via ``_eval_cache/``), and CSV/JSON export.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Exit status code (``0`` on success, ``1`` if no experiments are found).

    [PT-BR] Ponto de entrada principal da avaliação de métricas: carrega YAML,
    constrói cache GT compactado, executa modo de auditoria manual ou avaliação
    paralela retomável (via ``_eval_cache/``) e exporta CSVs/JSONs.

    Parâmetros:
        argv: Lista opcional de argumentos CLI.

    Retorno:
        Código de saída (``0`` em sucesso, ``1`` se nenhum experimento for encontrado).
    """
    args = parse_args(argv)
    config_path = resolve_project_path(args.config)
    config = load_config(config_path)
    caminhos = config.get("caminhos", {})
    eval_cfg = config.get("avaliacao_estatistica", {})

    cache_root = resolve_project_path(caminhos.get("cache_predicoes_dir", "cache_predicoes"))
    output_dir = (
        resolve_project_path(args.output_dir)
        if args.output_dir is not None
        else resolve_project_path(caminhos.get("resultados_dir", "outputs"))
    )
    cal_json = (
        resolve_project_path(args.calibration_json)
        if args.calibration_json is not None
        else resolve_project_path(
            caminhos.get("parametros_v_calibrados_json", "outputs/parametros_v_calibrados.json")
        )
    )
    boundary_tol = (
        int(args.boundary_tol_px)
        if args.boundary_tol_px is not None
        else int(eval_cfg.get("boundary_f1_tolerancia_px", 5))
    )
    iou_thresholds = tuple(
        float(x) for x in eval_cfg.get("iou_thresholds", DEFAULT_IOU_THRESHOLDS)
    )
    n_audit = (
        int(args.n_auditoria)
        if args.n_auditoria is not None
        else int(eval_cfg.get("subconjunto_decomposicao_erro_n", 40))
    )

    params_hsv, params_exg, morph_params = mve.carregar_parametros_calibrados(
        calibration_json=cal_json,
        config_path=config_path,
    )
    records = load_test_split_records(config, split_name=args.split)

    metodos_v = list(args.metodos_v)
    if args.proxy_auditoria_v and "exg" not in metodos_v:
        metodos_v.append("exg")

    eval_output_dir = output_dir
    audit_masks_dir = (
        resolve_project_path(args.audit_masks_dir)
        if args.audit_masks_dir
        else (
            output_dir / "auditoria_manual" / "mascaras_manuais_real"
            if args.somente_decomposicao
            else None
        )
    )
    use_proxy = bool(args.proxy_auditoria_v)

    if args.somente_decomposicao:
        if audit_masks_dir is None or not audit_masks_dir.is_dir():
            raise FileNotFoundError(
                f"Diretório de máscaras manuais não encontrado: '{audit_masks_dir}'."
            )
        audit_records = [
            rec
            for rec in records
            if (audit_masks_dir / f"{rec['image_id']}_weed_real.png").is_file()
            or (audit_masks_dir / f"{rec['image_id']}.png").is_file()
        ]
        if not audit_records:
            raise RuntimeError("Nenhuma imagem correspondente encontrada em --audit-masks-dir.")

        gt_cache = build_ground_truth_cache(
            records=audit_records,
            metodos_v=metodos_v,
            params_hsv=params_hsv,
            params_exg=params_exg,
            morph_params=morph_params,
            cache_root=cache_root,
            split_name=args.split,
        )
        oracle_v_rows = compute_oracle_v_validation(gt_cache, metodos_v, audit_masks_dir)
        experiments = discover_experiments(cache_root, selected_experiments=args.experiments)
        if not experiments:
            print(f"Nenhum experimento encontrado em '{format_portable_path(cache_root)}'.")
            return 1

        all_decomp: List[dict] = []
        max_workers = min(12, os.cpu_count() or 1, len(audit_records))
        print(
            f"[AUDIT] Calculando decomposição formal em {len(audit_records)} imagens "
            f"x {len(experiments)} experimentos ({max_workers} threads)...",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futs = [
                executor.submit(
                    evaluate_image_across_experiments_decomp,
                    rec,
                    gt_cache[rec["image_id"]],
                    experiments,
                    metodos_v,
                    morph_params,
                    args.split,
                    audit_masks_dir,
                )
                for rec in audit_records
            ]
            for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                all_decomp.extend(fut.result())
                if idx_done % 5 == 0 or idx_done == len(audit_records):
                    print(f"[AUDIT] {idx_done}/{len(audit_records)} imagens auditadas processadas.", flush=True)

        eval_output_dir.mkdir(parents=True, exist_ok=True)
        write_csv_rows(all_decomp, eval_output_dir / "decomposicao_erro.csv")
        write_csv_rows(oracle_v_rows, eval_output_dir / "validacao_v_auditoria_manual.csv")

        resumo_p = eval_output_dir / "resumo_avaliacao.json"
        summary_json = {}
        if resumo_p.is_file():
            try:
                summary_json = json.loads(resumo_p.read_text(encoding="utf-8"))
            except Exception:
                summary_json = {}
        summary_json["auditoria_manual_utc"] = datetime.now(timezone.utc).isoformat()
        summary_json["auditoria_manual_n_imagens"] = len(audit_records)
        summary_json["auditoria_manual_metodos_v"] = metodos_v
        arqs = summary_json.setdefault("arquivos_gerados", {})
        arqs["decomposicao_erro"] = format_portable_path(eval_output_dir / "decomposicao_erro.csv")
        arqs["validacao_v_auditoria_manual"] = format_portable_path(
            eval_output_dir / "validacao_v_auditoria_manual.csv"
        )
        resumo_p.write_text(json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[AUDIT] Concluído: {len(all_decomp)} linhas em decomposicao_erro.csv e "
            f"{len(oracle_v_rows)} em validacao_v_auditoria_manual.csv."
        )
        return 0

    gt_cache = build_ground_truth_cache(
        records=records,
        metodos_v=metodos_v,
        params_hsv=params_hsv,
        params_exg=params_exg,
        morph_params=morph_params,
        cache_root=cache_root,
        split_name=args.split,
    )

    if args.preparar_auditoria:
        audit_manifest = prepare_audit_subset(
            records=records,
            gt_cache=gt_cache,
            output_dir=output_dir / "auditoria_manual",
            n_audit=n_audit,
        )
        print(f"Subconjunto estratificado de auditoria gerado em: {format_portable_path(audit_manifest)}")

    experiments = discover_experiments(cache_root, selected_experiments=args.experiments)
    if not experiments:
        print(
            f"Nenhum experimento encontrado em '{format_portable_path(cache_root)}'. "
            "Execute inferencia_sam31.py / treino_baselines.py primeiro."
        )
        return 1

    all_per_image: List[dict] = []
    all_per_exp: List[dict] = []
    all_group_d: List[dict] = []
    all_f1_iou: List[dict] = []
    all_tradeoff: List[dict] = []
    all_decomp: List[dict] = []

    total_exps = len(experiments)
    eval_cache_dir = eval_output_dir / "_eval_cache"
    eval_cache_dir.mkdir(parents=True, exist_ok=True)
    results_by_id: Dict[str, Dict[str, Any]] = {}
    pending_exps: List[dict] = []

    for exp_entry in experiments:
        exp_id = str(exp_entry["meta"].get("experimento_id", exp_entry["exp_dir"].name))
        cache_p = eval_cache_dir / f"{exp_id}.json"
        if cache_p.is_file():
            try:
                with cache_p.open("r", encoding="utf-8") as handle:
                    results_by_id[exp_id] = json.load(handle)
                continue
            except Exception:
                pass
        pending_exps.append(exp_entry)

    if len(results_by_id) > 0:
        print(f"[EVAL] Reaproveitados {len(results_by_id)}/{total_exps} experimentos já avaliados em _eval_cache.", flush=True)

    def _persist_exp_result(exp_entry: dict, res: Dict[str, Any]) -> None:
        """
        [EN] Atomically persist one experiment's evaluation JSON into ``_eval_cache/``
        via temporary file + ``replace()`` so interrupted runs resume cleanly.

        Args:
            exp_entry: Experiment entry dictionary.
            res: Evaluation result dictionary returned by ``evaluate_single_experiment``.

        [PT-BR] Persiste atomicamente o JSON de avaliação de um experimento em
        ``_eval_cache/`` via arquivo temporário + ``replace()`` para retomada segura.

        Parâmetros:
            exp_entry: Dicionário do experimento.
            res: Dicionário de resultados retornado por ``evaluate_single_experiment``.
        """
        exp_id = str(exp_entry["meta"].get("experimento_id", exp_entry["exp_dir"].name))
        results_by_id[exp_id] = res
        cache_p = eval_cache_dir / f"{exp_id}.json"
        tmp_p = eval_cache_dir / f"{exp_id}.tmp.json"
        try:
            with tmp_p.open("w", encoding="utf-8") as handle:
                json.dump(res, handle, ensure_ascii=False)
            tmp_p.replace(cache_p)
        except OSError:
            tmp_p.unlink(missing_ok=True)

    max_workers = min(4, os.cpu_count() or 1, len(pending_exps)) if pending_exps else 0
    if max_workers > 1 and len(pending_exps) > 4:
        print(
            f"[EVAL] Avaliando {len(pending_exps)} experimentos pendentes em paralelo ({max_workers} workers)...",
            flush=True,
        )
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_init_eval_worker,
            initargs=(
                gt_cache,
                metodos_v,
                iou_thresholds,
                DEFAULT_CONF_SWEEP,
                boundary_tol,
                morph_params,
                args.split,
                audit_masks_dir,
                use_proxy,
            ),
        ) as executor:
            future_to_exp = {
                executor.submit(_run_eval_worker, exp_entry): exp_entry
                for exp_entry in pending_exps
            }
            for done_local, fut in enumerate(concurrent.futures.as_completed(future_to_exp), start=1):
                exp_entry = future_to_exp[fut]
                res = fut.result()
                _persist_exp_result(exp_entry, res)
                done_global = len(results_by_id)
                if done_local % 5 == 0 or done_global == total_exps:
                    print(f"[EVAL] {done_global}/{total_exps} experimentos processados.", flush=True)
    else:
        for exp_entry in pending_exps:
            res = evaluate_single_experiment(
                exp_entry=exp_entry,
                gt_cache=gt_cache,
                metodos_v=metodos_v,
                iou_thresholds=iou_thresholds,
                conf_thresholds=DEFAULT_CONF_SWEEP,
                boundary_tol_px=boundary_tol,
                morph_params=morph_params,
                split_name=args.split,
                audit_masks_dir=audit_masks_dir,
                proxy_audit_v=use_proxy,
            )
            _persist_exp_result(exp_entry, res)
            done_global = len(results_by_id)
            if done_global % 5 == 0 or done_global == total_exps:
                print(f"[EVAL] {done_global}/{total_exps} experimentos processados.", flush=True)

    for exp_entry in experiments:
        exp_id = str(exp_entry["meta"].get("experimento_id", exp_entry["exp_dir"].name))
        res = results_by_id[exp_id]
        all_per_image.extend(res["per_image"])
        all_per_exp.extend(res["per_experiment"])
        all_group_d.extend(res["group_d"])
        all_f1_iou.extend(res["f1_iou_curve"])
        all_tradeoff.extend(res["tradeoff_curve"])
        all_decomp.extend(res["error_decomposition"])

    eval_output_dir.mkdir(parents=True, exist_ok=True)
    write_csv_rows(all_per_image, eval_output_dir / "metricas_por_imagem.csv")
    write_csv_rows(all_per_exp, eval_output_dir / "metricas_por_experimento.csv")
    write_csv_rows(all_group_d, eval_output_dir / "metricas_grupo_d_por_categoria.csv")
    write_csv_rows(all_f1_iou, eval_output_dir / "curva_f1_iou.csv")
    write_csv_rows(all_tradeoff, eval_output_dir / "curva_tradeoff_confianca.csv")
    if all_decomp:
        write_csv_rows(all_decomp, eval_output_dir / "decomposicao_erro.csv")

    summary_json = {
        "gerado_em_utc": datetime.now(timezone.utc).isoformat(),
        "split_avaliado": args.split,
        "n_imagens": len(records),
        "n_experimentos": len(experiments),
        "metodos_v": metodos_v,
        "boundary_f1_tolerancia_px": boundary_tol,
        "iou_thresholds": list(iou_thresholds),
        "arquivos_gerados": {
            "metricas_por_imagem": format_portable_path(eval_output_dir / "metricas_por_imagem.csv"),
            "metricas_por_experimento": format_portable_path(eval_output_dir / "metricas_por_experimento.csv"),
            "metricas_grupo_d": format_portable_path(eval_output_dir / "metricas_grupo_d_por_categoria.csv"),
            "curva_f1_iou": format_portable_path(eval_output_dir / "curva_f1_iou.csv"),
            "curva_tradeoff_confianca": format_portable_path(eval_output_dir / "curva_tradeoff_confianca.csv"),
            "decomposicao_erro": format_portable_path(eval_output_dir / "decomposicao_erro.csv")
            if all_decomp
            else None,
        },
    }
    with (eval_output_dir / "resumo_avaliacao.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_json, handle, indent=2, ensure_ascii=False)

    print(
        f"Avaliação concluída para {len(experiments)} experimento(s) em '{args.split}' "
        f"({len(records)} imagens) -> {format_portable_path(eval_output_dir)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
