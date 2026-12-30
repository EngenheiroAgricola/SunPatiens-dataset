#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
[EN] Semantic Vegetation Exclusion & Total Vegetation Mask (V) Calibration
[PT-BR] Exclusão Semântica de Vegetação e Calibração da Máscara de Vegetação Total (V)
===============================================================================

Metadata / Metadados:
    - Authors / Autores : <PREENCHER AUTORES>
    - Repository DOI    : <DEFINIR DOI>
    - Dataverse DOI     : <DEFINIR DATAVERSE DOI>
    - License / Licença : MIT (Code)

[EN] Scientific Objective:
    Implements the mandatory semantic-exclusion operational rule for detecting
    weeds in ornamental SunPatiens (Impatiens x hybrida) beds without pixel-level
    manual annotations of individual weed instances:

        M_weed = V \\ M_crop = V & (~M_crop)

    Methodological principles strictly enforced by this module:
      1. Zero Test Leakage: Calibration of total vegetation mask V (HSV and
         Excess Green — ExG) is STRICTLY restricted to the `val_calibracao`
         subsplit (15 images held inside `treino_70`), with an explicit runtime
         assertion blocking any sample from `teste_30`.
      2. Fair Model Comparison: IDENTICAL morphological post-processing
         (opening 3x3 -> closing 3x3 -> connected-component area filtering
         >= `area_minima_px`) is applied uniformly to all evaluated architectures
         (SAM 3, SAM 3.1, YOLO, Mask R-CNN, U-Net, Grounding DINO+SAM, YOLOE).
      3. Ablation Support: Uniform interface for classical indices (`hsv`, `exg`,
         `hsv_and_exg`, `hsv_or_exg`) and external foundation-model masks
         (`sam31_texto`) to support ablation between classical V and text-prompted V.

    Manuscript Mapping:
      - Materials and Methods — Semantic Exclusion Rule, Vegetation Mask V
        Calibration Protocol, and Morphological Post-Processing.
      - Experimental Ablation — Classical Color Indices (HSV/ExG) vs.
        Foundation-Model Vegetation Prior (`sam31_texto`).

    Mathematical Definitions:
      - OpenCV HSV vegetation predicate (H in [0, 179], S, V in [0, 255]):
            V_hsv(y, x) = [H_min <= H <= H_max] & [S_min <= S <= S_max]
                          & [V_min <= V <= V_max]
      - Excess Green (ExG) index (float32 BGR channels):
            ExG(y, x) = 2 * G(y, x) - R(y, x) - B(y, x)
            V_exg(y, x) = [ExG(y, x) > tau_exg]
      - Logical combinations:
            V_and = V_hsv & V_exg,    V_or = V_hsv | V_exg
      - Standardized morphological operator Phi(M):
            M_open  = erode/dilate opening  with structuring element K (3x3)
            M_close = dilate/erode closing  with structuring element K (3x3)
            Phi(M)  = { c in CC_8(M_close) : |c| >= A_min }
      - Semantic exclusion & weed-density metric:
            M_crop_proc = Phi(M_crop)
            M_weed_raw  = V & (~M_crop_proc)
            M_weed      = Phi(M_weed_raw)
            D_weed (%)  = (|M_weed| / (H * W)) * 100
      - Composite reference-free calibration score on `val_calibracao`:
            S = 0.40 * R_foliage + 0.30 * Sp_soil
                + 0.15 * Sp_petals + 0.15 * IoU(V_raw, Phi(V_raw))
      - Reference-based evaluation (when `ref_v_dir` is provided):
            IoU = |V_pred & V_ref| / |V_pred | V_ref|
            Dice = 2 * |V_pred & V_ref| / (|V_pred| + |V_ref|)

    Inputs / Outputs:
      - `calibrar` subcommand reads `manifest_split_70_30.csv` + `treino_70/`
        and writes `outputs/parametros_v_calibrados.json`.
      - `aplicar` subcommand reads `--images-dir` + `--crop-masks-dir` (plus
        optional `--external-v-dir`) and writes `mascaras_invasora/*.png`,
        `mascaras_vegetacao_v/*.png`, and `resumo_exclusao_semantica.csv`.

    CLI Usage Examples:
      python fontes/mascara_vegetacao_exclusao.py calibrar
      python fontes/mascara_vegetacao_exclusao.py aplicar \
          --images-dir Sumpatiens_70_30/teste_30 \
          --crop-masks-dir outputs/pred_cultura \
          --output-dir outputs/exclusao_hsv \
          --metodo-v hsv

[PT-BR] Objetivo Científico:
    Implementa a regra operacional obrigatória de exclusão semântica para detecção
    de plantas invasoras em cultivos ornamentais de SunPatiens (Impatiens x hybrida)
    sem anotação manual pixel a pixel das daninhas:

        M_invasora = V - M_cultura = V & (~M_cultura)

    Princípios metodológicos assegurados rigorosamente neste módulo:
      1. Zero Vazamento de Teste: A calibração da máscara de vegetação total V
         (HSV e Excess Green — ExG) é ESTRITAMENTE restrita ao subconjunto
         `val_calibracao` (15 imagens reservadas dentro de `treino_70`), com
         bloqueio explícito em tempo de execução contra uso de `teste_30`.
      2. Comparação Justa entre Modelos: Pós-processamento morfológico IDÊNTICO
         (abertura 3x3 -> fechamento 3x3 -> remoção de componentes conexos com
         área < `area_minima_px`) para todos os modelos avaliados (SAM 3, SAM 3.1,
         YOLO, Mask R-CNN, U-Net, Grounding DINO+SAM, YOLOE).
      3. Suporte a Ablação: Interface uniforme para índices clássicos (`hsv`,
         `exg`, `hsv_and_exg`, `hsv_or_exg`) e máscara externa `sam31_texto`
         (estudo de ablação entre V clássico e V por modelo fundacional).

    Mapeamento no Manuscrito:
      - Materiais e Métodos — Regra de Exclusão Semântica, Protocolo de
        Calibração da Máscara V e Pós-Processamento Morfológico.
      - Estudo de Ablação — Índices Clássicos de Cor (HSV/ExG) vs. Máscara de
        Vegetação por Modelo Fundacional (`sam31_texto`).

    Definições Matemáticas:
      - Predicado de vegetação HSV OpenCV (H em [0, 179], S, V em [0, 255]):
            V_hsv(y, x) = [H_min <= H <= H_max] & [S_min <= S <= S_max]
                          & [V_min <= V <= V_max]
      - Índice Excess Green (ExG, canais BGR em float32):
            ExG(y, x) = 2 * G(y, x) - R(y, x) - B(y, x)
            V_exg(y, x) = [ExG(y, x) > tau_exg]
      - Combinações lógicas:
            V_and = V_hsv & V_exg,    V_or = V_hsv | V_exg
      - Operador morfológico padronizado Phi(M):
            M_open  = abertura morfológica com elemento estruturante K (3x3)
            M_close = fechamento morfológico com elemento estruturante K (3x3)
            Phi(M)  = { c em CC_8(M_close) : |c| >= A_min }
      - Exclusão semântica e densidade de infestação:
            M_cultura_trat = Phi(M_cultura)
            M_invasora_bruta = V & (~M_cultura_trat)
            M_invasora = Phi(M_invasora_bruta)
            D_invasora (%) = (|M_invasora| / (H * W)) * 100
      - Escore composto sem referência externa em `val_calibracao`:
            S = 0.40 * R_folhagem + 0.30 * Sp_solo
                + 0.15 * Sp_petalas + 0.15 * IoU(V_bruto, Phi(V_bruto))
      - Avaliação com máscara de referência (quando `ref_v_dir` é fornecido):
            IoU = |V_pred & V_ref| / |V_pred | V_ref|
            Dice = 2 * |V_pred & V_ref| / (|V_pred| + |V_ref|)

    Entradas / Saídas:
      - Subcomando `calibrar`: lê `manifest_split_70_30.csv` + `treino_70/` e
        grava `outputs/parametros_v_calibrados.json`.
      - Subcomando `aplicar`: lê `--images-dir` + `--crop-masks-dir` (e opcional
        `--external-v-dir`) e grava `mascaras_invasora/*.png`,
        `mascaras_vegetacao_v/*.png` e `resumo_exclusao_semantica.csv`.

    Exemplos de Uso CLI:
      python fontes/mascara_vegetacao_exclusao.py calibrar
      python fontes/mascara_vegetacao_exclusao.py aplicar \
          --images-dir Sumpatiens_70_30/teste_30 \
          --crop-masks-dir outputs/pred_cultura \
          --output-dir outputs/exclusao_hsv \
          --metodo-v hsv
"""

# [EN] Standard and third-party imports | [PT-BR] Importações padrão e de terceiros
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np


# =============================================================================
# [EN] Default Paths & Configuration Locations
# [PT-BR] Caminhos Padrão e Localizações de Configuração
# =============================================================================

# [EN] Repository root derived from `<root>/fontes/<script>.py` | [PT-BR] Raiz do repositório derivada de `<raiz>/fontes/<script>.py`
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
# [EN] Central experiment YAML holding default thresholds and calibration grids | [PT-BR] YAML central do experimento com limiares padrão e grades de calibração
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "fontes" / "config_experimento.yaml"
# [EN] Output JSON storing calibrated HSV/ExG parameters frozen on val_calibracao | [PT-BR] JSON de saída com parâmetros HSV/ExG congelados em val_calibracao
DEFAULT_CALIBRATION_JSON: Path = PROJECT_ROOT / "outputs" / "parametros_v_calibrados.json"


# =============================================================================
# [EN] Immutable Parameter Schemas & Result Containers
# [PT-BR] Esquemas Imutáveis de Parâmetros e Contêineres de Resultado
# =============================================================================

@dataclass(frozen=True)
class ParametrosHSV:
    """
    [EN] Immutable thresholds in OpenCV HSV color space (`H in [0, 179]`, `S, V in [0, 255]`).

         OpenCV halves the hue circle (`0..360 deg` -> `0..179`) to fit `uint8`;
         default hue bounds `[25, 95]` span yellow-green through emerald foliage.

    [PT-BR] Limiares imutáveis no espaço HSV do OpenCV (`H em [0, 179]`, `S, V em [0, 255]`).

            O OpenCV reduz o matiz pela metade (`0..360°` -> `0..179`) para caber em
            `uint8`; a faixa padrão `[25, 95]` cobre folhagem verde-amarelada a esmeralda.
    """

    h_min: int = 25
    h_max: int = 95
    s_min: int = 40
    s_max: int = 255
    v_min: int = 40
    v_max: int = 255


@dataclass(frozen=True)
class ParametrosExG:
    """
    [EN] Immutable threshold for the Excess Green index: `ExG = 2*G - R - B > limiar`.

    [PT-BR] Limiar imutável do índice Excess Green: `ExG = 2*G - R - B > limiar`.
    """

    limiar: float = 25.0


@dataclass(frozen=True)
class ParametrosMorfologia:
    """
    [EN] Identical morphological post-processing parameters shared across all models.

         Enforces an unbiased evaluation protocol by applying the exact same
         opening, closing, and minimum connected-component area filter to both
         crop predictions and post-subtraction weed masks.

    [PT-BR] Parâmetros idênticos de pós-processamento morfológico para todos os modelos.

            Assegura avaliação isenta aplicando exatamente a mesma abertura,
            fechamento e filtro de área mínima de componentes conexos tanto às
            predições da cultura quanto às máscaras de invasoras pós-subtração.
    """

    kernel_formato: str = "rect"
    kernel_tamanho: int = 3
    abertura_iteracoes: int = 1
    fechamento_iteracoes: int = 1
    area_minima_px: int = 50
    aplicar_em_cultura: bool = True
    aplicar_em_invasora: bool = True


@dataclass
class ResultadoExclusaoSemantica:
    """
    [EN] Full semantic-exclusion result bundle and area metrics for a single image.

         Retains intermediate masks (`bruta` vs `tratada`) so downstream scripts
         can audit boundary artifacts introduced or removed by morphology.

    [PT-BR] Resultado completo da exclusão semântica e métricas de área para uma imagem.

            Preserva máscaras intermediárias (`bruta` vs `tratada`) para permitir
            auditoria dos artefatos de borda introduzidos ou removidos pela morfologia.
    """

    mascara_vegetacao: np.ndarray
    mascara_cultura_bruta: np.ndarray
    mascara_cultura_tratada: np.ndarray
    mascara_invasora_bruta: np.ndarray
    mascara_invasora: np.ndarray
    metodo_v: str
    area_total_px: int
    area_vegetacao_px: int
    area_cultura_px: int
    area_invasora_px: int
    densidade_invasora_pct: float


# =============================================================================
# [EN] Path & Experiment Configuration Helpers
# [PT-BR] Utilitários de Caminhos e Configuração do Experimento
# =============================================================================

def format_portable_path(path: Path, base_dir: Path = PROJECT_ROOT) -> str:
    """
    [EN] Return a portable POSIX path relative to the repository root.

    [PT-BR] Retorna caminho POSIX relativo à raiz do repositório.

    Args / Parâmetros:
        path (Path):
            [EN] Path to normalize.
            [PT-BR] Caminho a normalizar.
        base_dir (Path):
            [EN] Reference root directory (default: `PROJECT_ROOT`).
            [PT-BR] Diretório raiz de referência (padrão: `PROJECT_ROOT`).

    Returns / Retorno:
        str:
            [EN] Relative POSIX path string (or filename fallback on cross-drive).
            [PT-BR] String de caminho relativo POSIX (ou nome do arquivo em discos distintos).
    """
    resolved = path.resolve()
    try:
        return resolved.relative_to(base_dir).as_posix()
    except ValueError:
        try:
            return Path(os.path.relpath(resolved, base_dir)).as_posix()
        except ValueError:
            return resolved.name


def carregar_config_experimento(config_path: Path = DEFAULT_CONFIG_PATH) -> dict:
    """
    [EN] Load `config_experimento.yaml` if PyYAML is installed; otherwise return `{}`.

    [PT-BR] Carrega `config_experimento.yaml` se PyYAML estiver disponível; caso contrário usa defaults.

    Args / Parâmetros:
        config_path (Path):
            [EN] Path to the experiment YAML configuration file.
            [PT-BR] Caminho para o arquivo YAML de configuração do experimento.

    Returns / Retorno:
        dict:
            [EN] Parsed YAML configuration dictionary (empty dict on fallback).
            [PT-BR] Dicionário YAML carregado (dicionário vazio em fallback).
    """
    if config_path.is_file():
        try:
            import yaml  # type: ignore

            with config_path.open("r", encoding="utf-8") as handle:
                return yaml.safe_load(handle) or {}
        except ImportError:
            # [EN] Graceful fallback when optional PyYAML dependency is absent | [PT-BR] Fallback gracioso quando PyYAML não está instalado
            pass
    return {}


def obter_parametros_padrao(
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> Tuple[ParametrosHSV, ParametrosExG, ParametrosMorfologia, dict]:
    """
    [EN] Resolve default HSV, ExG, morphology parameters and calibration search grids.

    [PT-BR] Obtém parâmetros padrão de HSV, ExG, morfologia e grade de calibração.

    Args / Parâmetros:
        config_path (Path):
            [EN] Optional YAML file overriding built-in defaults.
            [PT-BR] Arquivo YAML opcional que sobrescreve os padrões internos.

    Returns / Retorno:
        Tuple[ParametrosHSV, ParametrosExG, ParametrosMorfologia, dict]:
            [EN] Default `(params_hsv, params_exg, params_morph, grid_cfg)`.
            [PT-BR] Tupla `(params_hsv, params_exg, params_morph, grid_cfg)`.
    """
    cfg = carregar_config_experimento(config_path)
    excl = cfg.get("exclusao_semantica", {})

    hsv_cfg = excl.get("hsv_padrao", {})
    params_hsv = ParametrosHSV(
        h_min=int(hsv_cfg.get("h_min", 25)),
        h_max=int(hsv_cfg.get("h_max", 95)),
        s_min=int(hsv_cfg.get("s_min", 40)),
        s_max=int(hsv_cfg.get("s_max", 255)),
        v_min=int(hsv_cfg.get("v_min", 40)),
        v_max=int(hsv_cfg.get("v_max", 255)),
    )

    exg_cfg = excl.get("exg_padrao", {})
    params_exg = ParametrosExG(limiar=float(exg_cfg.get("limiar", 25.0)))

    morph_cfg = excl.get("morfologia", {})
    params_morph = ParametrosMorfologia(
        kernel_formato=str(morph_cfg.get("kernel_formato", "rect")),
        kernel_tamanho=int(morph_cfg.get("kernel_tamanho", 3)),
        abertura_iteracoes=int(morph_cfg.get("abertura_iteracoes", 1)),
        fechamento_iteracoes=int(morph_cfg.get("fechamento_iteracoes", 1)),
        area_minima_px=int(morph_cfg.get("area_minima_px", 50)),
        aplicar_em_cultura=bool(morph_cfg.get("aplicar_em_cultura", True)),
        aplicar_em_invasora=bool(morph_cfg.get("aplicar_em_invasora", True)),
    )

    # [EN] Default discrete grid for val_calibracao sweep | [PT-BR] Grade discreta padrão para varredura em val_calibracao
    grid_cfg = excl.get(
        "calibracao_grid",
        {
            "hsv": {
                "h_min": [20, 25, 30, 35],
                "h_max": [85, 90, 95, 100],
                "s_min": [25, 35, 40, 50, 60],
                "v_min": [25, 35, 40, 50],
            },
            "exg": {"limiar": [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]},
        },
    )
    return params_hsv, params_exg, params_morph, grid_cfg


# =============================================================================
# [EN] Standardized Morphological Post-Processing
# [PT-BR] Pós-Processamento Morfológico Padronizado
# =============================================================================

def construir_kernel_morfologico(kernel_formato: str, kernel_tamanho: int) -> np.ndarray:
    """
    [EN] Build the OpenCV morphological structuring element (`rect`, `ellipse`, or `cross`).

    [PT-BR] Constrói o elemento estruturante morfológico (`rect`, `ellipse` ou `cross`).

    Args / Parâmetros:
        kernel_formato (str):
            [EN] Kernel geometry name (`rect`, `ellipse`, `cross`).
            [PT-BR] Nome geométrico do kernel (`rect`, `ellipse`, `cross`).
        kernel_tamanho (int):
            [EN] Square kernel side length in pixels.
            [PT-BR] Lado do kernel quadrado em pixels.

    Returns / Retorno:
        np.ndarray:
            [EN] Binary structuring element matrix returned by `cv2.getStructuringElement`.
            [PT-BR] Matriz do elemento estruturante gerada por `cv2.getStructuringElement`.
    """
    formato = kernel_formato.strip().lower()
    if formato == "ellipse":
        shape = cv2.MORPH_ELLIPSE
    elif formato == "cross":
        shape = cv2.MORPH_CROSS
    else:
        shape = cv2.MORPH_RECT
    return cv2.getStructuringElement(shape, (int(kernel_tamanho), int(kernel_tamanho)))


def pos_processar_mascara(
    mascara: np.ndarray, params: ParametrosMorfologia | None = None
) -> np.ndarray:
    """
    [EN] Apply standardized morphological post-processing (opening -> closing -> min area).

         This operator MUST remain identical across all evaluated models (SAM 3,
         SAM 3.1, YOLO, Mask R-CNN, U-Net, Grounding DINO+SAM, YOLOE) to ensure
         strictly fair benchmarking.

    [PT-BR] Aplica pós-processamento morfológico padronizado (abertura -> fechamento -> área mínima).

            Este operador DEVE ser idêntico para todos os modelos (SAM 3, SAM 3.1,
            YOLO, Mask R-CNN, U-Net, Grounding DINO+SAM, YOLOE) para comparação justa.

    Args / Parâmetros:
        mascara (np.ndarray):
            [EN] Input binary/boolean mask (any non-zero value treated as foreground).
            [PT-BR] Máscara binária/booleana de entrada (qualquer valor > 0 é primeiro plano).
        params (ParametrosMorfologia | None):
            [EN] Morphological parameters (defaults to `ParametrosMorfologia()`).
            [PT-BR] Parâmetros morfológicos (padrão: `ParametrosMorfologia()`).

    Returns / Retorno:
        np.ndarray:
            [EN] Cleaned boolean mask of identical `(H, W)` shape.
            [PT-BR] Máscara booleana limpa de mesma forma `(H, W)`.
    """
    if params is None:
        params = ParametrosMorfologia()

    bin_u8 = np.where(np.asarray(mascara) > 0, 255, 0).astype(np.uint8)
    # [EN] Fast exit for empty masks | [PT-BR] Saída rápida para máscaras vazias
    if not np.any(bin_u8):
        return np.zeros(bin_u8.shape, dtype=bool)

    kernel = construir_kernel_morfologico(params.kernel_formato, params.kernel_tamanho)
    # [EN] Step 1: Opening removes isolated salt noise / thin boundary spurs | [PT-BR] Etapa 1: Abertura remove ruído isolado e espículas finas de borda
    if params.abertura_iteracoes > 0:
        bin_u8 = cv2.morphologyEx(
            bin_u8, cv2.MORPH_OPEN, kernel, iterations=int(params.abertura_iteracoes)
        )
    # [EN] Step 2: Closing fills tiny internal pinholes inside foliage | [PT-BR] Etapa 2: Fechamento preenche pequenos buracos internos na folhagem
    if params.fechamento_iteracoes > 0:
        bin_u8 = cv2.morphologyEx(
            bin_u8, cv2.MORPH_CLOSE, kernel, iterations=int(params.fechamento_iteracoes)
        )

    # [EN] Step 3: Remove 8-connected components smaller than area_minima_px | [PT-BR] Etapa 3: Remove componentes 8-conexos menores que area_minima_px
    if params.area_minima_px > 1 and np.any(bin_u8):
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            (bin_u8 > 0).astype(np.uint8), connectivity=8
        )
        if num_labels > 1:
            areas = stats[:, cv2.CC_STAT_AREA]
            valid = areas >= int(params.area_minima_px)
            # [EN] Label 0 is always background and must remain False | [PT-BR] Rótulo 0 é sempre o fundo e deve permanecer False
            valid[0] = False
            return valid[labels]
        return np.zeros(bin_u8.shape, dtype=bool)

    return bin_u8 > 0


# =============================================================================
# [EN] Total Vegetation Mask (V) Computation: HSV, ExG, Hybrids & External
# [PT-BR] Cálculo da Máscara de Vegetação Total (V): HSV, ExG, Híbridos e Externa
# =============================================================================

def computar_mascara_v_hsv(
    image_bgr: np.ndarray, params: ParametrosHSV | None = None
) -> np.ndarray:
    """
    [EN] Segment total green vegetation `V` in OpenCV HSV color space.

    [PT-BR] Segmenta vegetação verde total `V` no espaço de cor HSV (OpenCV).

    Args / Parâmetros:
        image_bgr (np.ndarray):
            [EN] Input image in OpenCV BGR uint8 format `(H, W, 3)`.
            [PT-BR] Imagem de entrada no formato BGR uint8 do OpenCV `(H, W, 3)`.
        params (ParametrosHSV | None):
            [EN] HSV threshold bounds (defaults to `ParametrosHSV()`).
            [PT-BR] Limites de limiarização HSV (padrão: `ParametrosHSV()`).

    Returns / Retorno:
        np.ndarray:
            [EN] Boolean mask `V_hsv` of shape `(H, W)`.
            [PT-BR] Máscara booleana `V_hsv` de forma `(H, W)`.
    """
    if params is None:
        params = ParametrosHSV()
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower = (int(params.h_min), int(params.s_min), int(params.v_min))
    upper = (int(params.h_max), int(params.s_max), int(params.v_max))
    return cv2.inRange(hsv, lower, upper) > 0


def computar_mascara_v_exg(
    image_bgr: np.ndarray, params: ParametrosExG | None = None
) -> np.ndarray:
    """
    [EN] Segment total green vegetation `V` via Excess Green (`2G - R - B > limiar`).

         Casting to `float32` prevents `uint8` underflow/overflow when subtracting
         red and blue channels from `2*G`.

    [PT-BR] Segmenta vegetação verde total `V` pelo índice Excess Green (`2G - R - B > limiar`).

            A conversão para `float32` evita underflow/overflow de `uint8` ao
            subtrair os canais vermelho e azul de `2*G`.

    Args / Parâmetros:
        image_bgr (np.ndarray):
            [EN] Input image in OpenCV BGR format `(H, W, 3)`.
            [PT-BR] Imagem de entrada no formato BGR do OpenCV `(H, W, 3)`.
        params (ParametrosExG | None):
            [EN] ExG threshold parameter (defaults to `ParametrosExG()`).
            [PT-BR] Parâmetro de limiar ExG (padrão: `ParametrosExG()`).

    Returns / Retorno:
        np.ndarray:
            [EN] Boolean mask `V_exg` of shape `(H, W)`.
            [PT-BR] Máscara booleana `V_exg` de forma `(H, W)`.
    """
    if params is None:
        params = ParametrosExG()
    # [EN] Unpack BGR channels as float32 to prevent uint8 wrap-around | [PT-BR] Separa canais BGR como float32 para evitar wrap-around uint8
    b = image_bgr[:, :, 0].astype(np.float32)
    g = image_bgr[:, :, 1].astype(np.float32)
    r = image_bgr[:, :, 2].astype(np.float32)
    return (2.0 * g - r - b) > float(params.limiar)


def computar_mascara_vegetacao(
    image_bgr: np.ndarray,
    metodo: str = "hsv",
    params_hsv: ParametrosHSV | None = None,
    params_exg: ParametrosExG | None = None,
    mascara_externa: np.ndarray | None = None,
) -> np.ndarray:
    """
    [EN] Compute the binary total-vegetation mask `V` using the selected strategy.

         Supports classical color indices (`hsv`, `exg`), their logical fusion
         (`hsv_and_exg`, `hsv_or_exg`), and precomputed external masks
         (`sam31_texto` / `externa`), resizing mismatched external masks with
         nearest-neighbor interpolation to preserve binary topology.

    [PT-BR] Calcula a máscara binária de vegetação total `V` segundo o método selecionado.

            Suporta índices clássicos (`hsv`, `exg`), combinações lógicas
            (`hsv_and_exg`, `hsv_or_exg`) e máscaras externas pré-computadas
            (`sam31_texto` / `externa`), redimensionando via vizinho mais próximo
            para preservar a topologia binária.

    Args / Parâmetros:
        image_bgr (np.ndarray):
            [EN] Input BGR image `(H, W, 3)`.
            [PT-BR] Imagem BGR de entrada `(H, W, 3)`.
        metodo (str):
            [EN] Method selector: `hsv`, `exg`, `hsv_and_exg`, `hsv_or_exg`, or `sam31_texto`.
            [PT-BR] Seletor do método: `hsv`, `exg`, `hsv_and_exg`, `hsv_or_exg` ou `sam31_texto`.
        params_hsv (ParametrosHSV | None):
            [EN] HSV threshold parameters.
            [PT-BR] Parâmetros de limiar HSV.
        params_exg (ParametrosExG | None):
            [EN] ExG threshold parameter.
            [PT-BR] Parâmetro de limiar ExG.
        mascara_externa (np.ndarray | None):
            [EN] Required precomputed mask when `metodo` is `sam31_texto` or `externa`.
            [PT-BR] Máscara pré-computada obrigatória quando `metodo` é `sam31_texto` ou `externa`.

    Returns / Retorno:
        np.ndarray:
            [EN] Boolean total-vegetation mask `V` of shape `(H, W)`.
            [PT-BR] Máscara booleana de vegetação total `V` de forma `(H, W)`.
    """
    m = metodo.strip().lower()
    h, w = image_bgr.shape[:2]

    if m == "hsv":
        return computar_mascara_v_hsv(image_bgr, params_hsv)
    if m == "exg":
        return computar_mascara_v_exg(image_bgr, params_exg)
    if m == "hsv_and_exg":
        return computar_mascara_v_hsv(image_bgr, params_hsv) & computar_mascara_v_exg(
            image_bgr, params_exg
        )
    if m == "hsv_or_exg":
        return computar_mascara_v_hsv(image_bgr, params_hsv) | computar_mascara_v_exg(
            image_bgr, params_exg
        )
    if m in ("sam31_texto", "externa"):
        if mascara_externa is None:
            raise ValueError(
                f"Método '{metodo}' exige fornecimento de 'mascara_externa' pré-computada."
            )
        ext = np.asarray(mascara_externa) > 0
        # [EN] Nearest-neighbor resize keeps mask strictly binary | [PT-BR] Redimensionamento por vizinho mais próximo mantém a máscara estritamente binária
        if ext.shape[:2] != (h, w):
            ext = (
                cv2.resize(
                    ext.astype(np.uint8),
                    (w, h),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )
        return ext

    raise ValueError(
        f"Método de vegetação V desconhecido: '{metodo}'. "
        "Use 'hsv', 'exg', 'hsv_and_exg', 'hsv_or_exg' ou 'sam31_texto'."
    )


# =============================================================================
# [EN] Semantic Exclusion Rule: M_weed = V \ M_crop
# [PT-BR] Regra de Exclusão Semântica: M_invasora = V - M_cultura
# =============================================================================

def aplicar_exclusao_semantica(
    mascara_vegetacao: np.ndarray,
    mascara_cultura: np.ndarray,
    metodo_v: str = "hsv",
    morph_params: ParametrosMorfologia | None = None,
) -> ResultadoExclusaoSemantica:
    """
    [EN] Apply the mandatory operational rule `M_weed = V \\ M_crop` with identical morphology.

         Steps:
           1. Cast `V` and `M_crop` to boolean arrays and verify matching shapes.
           2. Standardize `M_crop` via `pos_processar_mascara` (if enabled).
           3. Subtract semantically: `M_weed_raw = V & (~M_crop_proc)`.
           4. Remove subtraction boundary slivers via `pos_processar_mascara` (if enabled).

    [PT-BR] Aplica a regra operacional obrigatória `M_invasora = V - M_cultura` com morfologia idêntica.

            Etapas:
              1. Converte `V` e `M_cultura` para booleanos e valida dimensões idênticas.
              2. Padroniza `M_cultura` com `pos_processar_mascara` (se habilitado).
              3. Subtrai semanticamente: `M_invasora_bruta = V & (~M_cultura_tratada)`.
              4. Remove artefatos de borda da subtração via `pos_processar_mascara` (se habilitado).

    Args / Parâmetros:
        mascara_vegetacao (np.ndarray):
            [EN] Total vegetation binary mask `V` of shape `(H, W)`.
            [PT-BR] Máscara binária de vegetação total `V` de forma `(H, W)`.
        mascara_cultura (np.ndarray):
            [EN] Crop canopy mask `M_crop` (predicted or ground-truth) of shape `(H, W)`.
            [PT-BR] Máscara do dossel da cultura `M_cultura` (predita ou gold) de forma `(H, W)`.
        metodo_v (str):
            [EN] Label documenting which `V` strategy produced `mascara_vegetacao`.
            [PT-BR] Rótulo documentando qual estratégia gerou `mascara_vegetacao`.
        morph_params (ParametrosMorfologia | None):
            [EN] Shared morphological parameters (defaults to `ParametrosMorfologia()`).
            [PT-BR] Parâmetros morfológicos compartilhados (padrão: `ParametrosMorfologia()`).

    Returns / Retorno:
        ResultadoExclusaoSemantica:
            [EN] Dataclass containing intermediate/final masks, pixel counts, and weed density (%).
            [PT-BR] Dataclass com máscaras intermediárias/finais, contagens de pixels e densidade (%).
    """
    if morph_params is None:
        morph_params = ParametrosMorfologia()

    v_mask = np.asarray(mascara_vegetacao) > 0
    c_raw = np.asarray(mascara_cultura) > 0
    if v_mask.shape != c_raw.shape:
        raise ValueError(
            f"Dimensões incompatíveis entre V {v_mask.shape} e M_cultura {c_raw.shape}."
        )

    c_proc = (
        pos_processar_mascara(c_raw, morph_params)
        if morph_params.aplicar_em_cultura
        else c_raw
    )
    # [EN] Core semantic-exclusion formula: M_weed = V \ M_crop | [PT-BR] Fórmula central de exclusão semântica: M_invasora = V - M_cultura
    weed_raw = v_mask & (~c_proc)
    weed_proc = (
        pos_processar_mascara(weed_raw, morph_params)
        if morph_params.aplicar_em_invasora
        else weed_raw
    )

    total_px = int(v_mask.size)
    area_v = int(np.count_nonzero(v_mask))
    area_c = int(np.count_nonzero(c_proc))
    area_w = int(np.count_nonzero(weed_proc))
    densidade_pct = (area_w / total_px * 100.0) if total_px > 0 else 0.0

    return ResultadoExclusaoSemantica(
        mascara_vegetacao=v_mask,
        mascara_cultura_bruta=c_raw,
        mascara_cultura_tratada=c_proc,
        mascara_invasora_bruta=weed_raw,
        mascara_invasora=weed_proc,
        metodo_v=metodo_v,
        area_total_px=total_px,
        area_vegetacao_px=area_v,
        area_cultura_px=area_c,
        area_invasora_px=area_w,
        densidade_invasora_pct=densidade_pct,
    )


def executar_exclusao_em_imagem(
    image_bgr: np.ndarray,
    mascara_cultura: np.ndarray,
    metodo_v: str = "hsv",
    params_hsv: ParametrosHSV | None = None,
    params_exg: ParametrosExG | None = None,
    mascara_v_externa: np.ndarray | None = None,
    morph_params: ParametrosMorfologia | None = None,
) -> ResultadoExclusaoSemantica:
    """
    [EN] Convenience wrapper computing `V` on a BGR image and applying `M_weed = V \\ M_crop`.

    [PT-BR] Computa `V` na imagem BGR e executa a exclusão semântica `M_invasora = V - M_cultura`.

    Args / Parâmetros:
        image_bgr (np.ndarray):
            [EN] Input BGR image `(H, W, 3)`.
            [PT-BR] Imagem BGR de entrada `(H, W, 3)`.
        mascara_cultura (np.ndarray):
            [EN] Crop mask `M_crop` of shape `(H, W)`.
            [PT-BR] Máscara da cultura `M_cultura` de forma `(H, W)`.
        metodo_v (str):
            [EN] Method used to compute `V`.
            [PT-BR] Método utilizado para computar `V`.
        params_hsv (ParametrosHSV | None):
            [EN] HSV threshold parameters.
            [PT-BR] Parâmetros de limiar HSV.
        params_exg (ParametrosExG | None):
            [EN] ExG threshold parameter.
            [PT-BR] Parâmetro de limiar ExG.
        mascara_v_externa (np.ndarray | None):
            [EN] Optional precomputed external vegetation mask.
            [PT-BR] Máscara externa de vegetação opcional.
        morph_params (ParametrosMorfologia | None):
            [EN] Shared morphological post-processing parameters.
            [PT-BR] Parâmetros compartilhados de pós-processamento morfológico.

    Returns / Retorno:
        ResultadoExclusaoSemantica:
            [EN] Complete semantic-exclusion output bundle.
            [PT-BR] Pacote completo de saída da exclusão semântica.
    """
    v_mask = computar_mascara_vegetacao(
        image_bgr=image_bgr,
        metodo=metodo_v,
        params_hsv=params_hsv,
        params_exg=params_exg,
        mascara_externa=mascara_v_externa,
    )
    return aplicar_exclusao_semantica(
        mascara_vegetacao=v_mask,
        mascara_cultura=mascara_cultura,
        metodo_v=metodo_v,
        morph_params=morph_params,
    )


# =============================================================================
# [EN] Leakage-Free Calibration of V on val_calibracao
# [PT-BR] Calibração sem Vazamento de V em val_calibracao
# =============================================================================

def carregar_registros_val_calibracao(
    manifest_csv: Path, treino_dir: Path
) -> List[dict]:
    """
    [EN] Load EXCLUSIVELY images flagged as `val_calibracao` in the 70/30 manifest.

         Enforces an explicit protocol assertion guaranteeing that no image from
         `teste_30` can ever enter the calibration loop.

    [PT-BR] Carrega EXCLUSIVAMENTE as imagens marcadas como `val_calibracao` no manifesto 70/30.

            Garante metodologicamente que nenhuma imagem de `teste_30` seja tocada
            durante a calibração de `V`.

    Args / Parâmetros:
        manifest_csv (Path):
            [EN] Path to `manifest_split_70_30.csv`.
            [PT-BR] Caminho para `manifest_split_70_30.csv`.
        treino_dir (Path):
            [EN] Path to the `treino_70/` directory containing paired JPG/JSON files.
            [PT-BR] Caminho para o diretório `treino_70/` contendo os pares JPG/JSON.

    Returns / Retorno:
        List[dict]:
            [EN] Verified records with keys `image_id`, `categoria`, `jpg_path`, `json_path`.
            [PT-BR] Registros verificados com chaves `image_id`, `categoria`, `jpg_path`, `json_path`.
    """
    if not manifest_csv.is_file():
        raise FileNotFoundError(
            f"Manifesto não encontrado: '{format_portable_path(manifest_csv)}'."
        )

    val_records: List[dict] = []
    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            split_name = row["split"].strip()
            subsplit_name = row["subsplit_treino"].strip()
            if subsplit_name != "val_calibracao":
                continue
            # [EN] STRICT LEAKAGE GUARD: abort if val_calibracao ever maps outside treino_70 | [PT-BR] BLOQUEIO DE VAZAMENTO: aborta se val_calibracao não pertencer a treino_70
            if split_name != "treino_70":
                raise RuntimeError(
                    f"Violação de protocolo: imagem '{row['image_id']}' marcada como "
                    f"val_calibracao pertence a split='{split_name}' (esperado treino_70)."
                )
            jpg_path = treino_dir / row["filename_jpg"].strip()
            json_path = treino_dir / row["filename_json"].strip()
            if not jpg_path.is_file() or not json_path.is_file():
                raise FileNotFoundError(f"Par ausente em val_calibracao: {jpg_path.name}")
            val_records.append(
                {
                    "image_id": row["image_id"].strip(),
                    "categoria": row["categoria"].strip().lower(),
                    "jpg_path": jpg_path,
                    "json_path": json_path,
                }
            )

    if not val_records:
        raise RuntimeError("Nenhuma imagem com subsplit_treino='val_calibracao' encontrada.")
    return val_records


def _rasterize_crop_from_json(json_path: Path, height: int, width: int) -> np.ndarray:
    """
    [EN] Rasterize `sunpatiens` polygons from a LabelMe JSON into a boolean mask.

    [PT-BR] Rasteriza polígonos `sunpatiens` de um JSON LabelMe para máscara booleana.

    Args / Parâmetros:
        json_path (Path):
            [EN] Path to the LabelMe `.json` annotation file.
            [PT-BR] Caminho para o arquivo `.json` de anotação LabelMe.
        height (int):
            [EN] Target mask height in pixels.
            [PT-BR] Altura alvo da máscara em pixels.
        width (int):
            [EN] Target mask width in pixels.
            [PT-BR] Largura alvo da máscara em pixels.

    Returns / Retorno:
        np.ndarray:
            [EN] Boolean crop mask of shape `(height, width)`.
            [PT-BR] Máscara booleana da cultura de forma `(height, width)`.
    """
    with json_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    mask = np.zeros((height, width), dtype=np.uint8)
    for shape in data.get("shapes", []):
        if str(shape.get("label", "")).strip().lower() != "sunpatiens":
            continue
        pts = np.asarray(shape.get("points", []), dtype=np.float64)
        if pts.ndim == 2 and len(pts) >= 3:
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    return mask > 0


def _avaliar_candidato_v_sem_ref(
    image_bgr: np.ndarray,
    hsv_img: np.ndarray,
    exg_map: np.ndarray,
    crop_mask: np.ndarray,
    v_raw: np.ndarray,
    morph_params: ParametrosMorfologia,
) -> Dict[str, float]:
    """
    [EN] Score a candidate vegetation mask `V` on a `val_calibracao` image without `V_ref`.

         Objective criteria avoiding any test-set leakage:
           - `recall_folhagem` (weight 0.40): capture of green foliage inside the
             gold crop canopy (excluding bright petals and deep shadows).
           - `especificidade_solo` (weight 0.30): rejection of achromatic/reddish
             soil or dark background outside the crop.
           - `rejeicao_petalas` (weight 0.15): rejection of non-green flowers/petals
             inside the ornamental SunPatiens canopy.
           - `estabilidade_morfologica` (weight 0.15): IoU between raw `V` and
             morphologically filtered `V` (penalizes speckled noise).

    [PT-BR] Avalia qualidade de uma máscara candidata `V` em uma imagem de `val_calibracao`.

            Critérios objetivos sem vazamento de teste:
              - `recall_folhagem` (peso 0.40): captura de folhagem verde dominante
                dentro da cultura gold (excluindo pétalas coloridas e sombras profundas).
              - `especificidade_solo` (peso 0.30): rejeição de solo/substrato
                acromático ou avermelhado fora da cultura.
              - `rejeicao_petalas` (peso 0.15): rejeição de flores/pétalas não verdes
                dentro do dossel ornamental de SunPatiens.
              - `estabilidade_morfologica` (peso 0.15): IoU entre `V` bruto e `V`
                pós-processado (penaliza ruído pontual).

    Args / Parâmetros:
        image_bgr (np.ndarray):
            [EN] Evaluated BGR image `(H, W, 3)`.
            [PT-BR] Imagem BGR avaliada `(H, W, 3)`.
        hsv_img (np.ndarray):
            [EN] Precomputed OpenCV HSV representation of `image_bgr`.
            [PT-BR] Representação HSV OpenCV pré-computada de `image_bgr`.
        exg_map (np.ndarray):
            [EN] Precomputed `float32` Excess Green map.
            [PT-BR] Mapa Excess Green `float32` pré-computado.
        crop_mask (np.ndarray):
            [EN] Gold boolean crop mask `M_crop`.
            [PT-BR] Máscara booleana gold da cultura `M_cultura`.
        v_raw (np.ndarray):
            [EN] Candidate raw boolean vegetation mask `V`.
            [PT-BR] Máscara booleana candidata bruta `V`.
        morph_params (ParametrosMorfologia):
            [EN] Scale-adjusted morphological parameters.
            [PT-BR] Parâmetros morfológicos ajustados à escala.

    Returns / Retorno:
        Dict[str, float]:
            [EN] Dictionary with `score` and the four individual criterion values.
            [PT-BR] Dicionário com `score` e os quatro critérios individuais.
    """
    b = image_bgr[:, :, 0].astype(np.int16)
    g = image_bgr[:, :, 1].astype(np.int16)
    r = image_bgr[:, :, 2].astype(np.int16)
    val_channel = hsv_img[:, :, 2]

    # [EN] Proxy regions derived solely from gold crop geometry and color dominance | [PT-BR] Regiões-proxy derivadas apenas da geometria gold e dominância cromática
    folhagem_verde = crop_mask & (g > r + 5) & (g > b + 5) & (val_channel >= 30)
    petalas_ou_nao_verde = crop_mask & ((r > g + 15) | (b > g + 15))
    solo_nao_verde = (~crop_mask) & ((r >= g + 8) | (val_channel < 25)) & (exg_map <= 0.0)

    n_folhagem = int(np.count_nonzero(folhagem_verde))
    recall_folhagem = (
        float(np.count_nonzero(v_raw & folhagem_verde)) / n_folhagem
        if n_folhagem > 0
        else 1.0
    )

    n_solo = int(np.count_nonzero(solo_nao_verde))
    especificidade_solo = (
        1.0 - float(np.count_nonzero(v_raw & solo_nao_verde)) / n_solo
        if n_solo > 0
        else 1.0
    )

    n_petalas = int(np.count_nonzero(petalas_ou_nao_verde))
    rejeicao_petalas = (
        1.0 - float(np.count_nonzero(v_raw & petalas_ou_nao_verde)) / n_petalas
        if n_petalas > 0
        else 1.0
    )

    # [EN] Morphological stability penalizes salt-and-pepper fragmentation | [PT-BR] Estabilidade morfológica penaliza fragmentação tipo sal-e-pimenta
    v_morph = pos_processar_mascara(v_raw, morph_params)
    uniao = int(np.count_nonzero(v_raw | v_morph))
    inter = int(np.count_nonzero(v_raw & v_morph))
    estabilidade = float(inter) / float(uniao) if uniao > 0 else 1.0

    # [EN] Weighted composite calibration objective | [PT-BR] Função-objetivo composta ponderada de calibração
    score = (
        0.40 * recall_folhagem
        + 0.30 * especificidade_solo
        + 0.15 * rejeicao_petalas
        + 0.15 * estabilidade
    )
    return {
        "score": score,
        "recall_folhagem": recall_folhagem,
        "especificidade_solo": especificidade_solo,
        "rejeicao_petalas": rejeicao_petalas,
        "estabilidade_morfologica": estabilidade,
    }


def _avaliar_contra_referencia(
    v_pred: np.ndarray, v_ref: np.ndarray
) -> Dict[str, float]:
    """
    [EN] Compute IoU and Dice similarity against a reference mask `V_ref`.

    [PT-BR] Calcula IoU e Dice contra máscara de referência `V_ref` quando disponível.

    Args / Parâmetros:
        v_pred (np.ndarray):
            [EN] Predicted boolean vegetation mask.
            [PT-BR] Máscara booleana predita de vegetação.
        v_ref (np.ndarray):
            [EN] Reference boolean mask `V_ref`.
            [PT-BR] Máscara booleana de referência `V_ref`.

    Returns / Retorno:
        Dict[str, float]:
            [EN] Metrics dictionary with `score` (= IoU), `iou`, and `dice`.
            [PT-BR] Dicionário de métricas com `score` (= IoU), `iou` e `dice`.
    """
    inter = int(np.count_nonzero(v_pred & v_ref))
    uniao = int(np.count_nonzero(v_pred | v_ref))
    soma = int(np.count_nonzero(v_pred)) + int(np.count_nonzero(v_ref))
    iou = float(inter) / float(uniao) if uniao > 0 else 1.0
    dice = (2.0 * float(inter)) / float(soma) if soma > 0 else 1.0
    return {"score": iou, "iou": iou, "dice": dice}


def calibrar_v_em_val_calibracao(
    manifest_csv: Path,
    treino_dir: Path,
    output_json: Path = DEFAULT_CALIBRATION_JSON,
    config_path: Path = DEFAULT_CONFIG_PATH,
    ref_v_dir: Path | None = None,
    escala_max_lado: int = 1024,
) -> dict:
    """
    [EN] Grid-search calibrate HSV and ExG thresholds exclusively on `val_calibracao`.

         When `ref_v_dir` supplies binary reference masks for `val_calibracao`,
         maximizes mean IoU directly against them; otherwise optimizes the
         composite reference-free foliage/soil/petal/stability score. Also logs
         mean HSV-vs-ExG agreement IoU for cross-method sanity verification.

    [PT-BR] Calibra os limiares de HSV e ExG exclusivamente sobre `val_calibracao`.

            Se `ref_v_dir` contiver máscaras binárias de referência para `val_calibracao`,
            otimiza o IoU diretamente contra tais máscaras; caso contrário, utiliza o
            critério composto de sensibilidade à folhagem verde da cultura + especificidade
            contra solo/pétalas + estabilidade morfológica. Também registra o IoU médio
            de concordância entre HSV e ExG para verificação cruzada.

    Args / Parâmetros:
        manifest_csv (Path):
            [EN] Path to `manifest_split_70_30.csv`.
            [PT-BR] Caminho para `manifest_split_70_30.csv`.
        treino_dir (Path):
            [EN] Path to `treino_70/` containing calibration images and JSONs.
            [PT-BR] Caminho para `treino_70/` contendo imagens e JSONs de calibração.
        output_json (Path):
            [EN] Output path for calibrated parameters JSON.
            [PT-BR] Caminho de saída do JSON de parâmetros calibrados.
        config_path (Path):
            [EN] Path to `config_experimento.yaml`.
            [PT-BR] Caminho para `config_experimento.yaml`.
        ref_v_dir (Path | None):
            [EN] Optional directory of `<image_id>.png` reference masks `V_ref`.
            [PT-BR] Diretório opcional de máscaras de referência `<image_id>.png` `V_ref`.
        escala_max_lado (int):
            [EN] Maximum image side (px) used during grid search for speed (area_minima_px scaled by `scale^2`).
            [PT-BR] Maior lado da imagem (px) usado na busca em grade (area_minima_px escalado por `scale^2`).

    Returns / Retorno:
        dict:
            [EN] Full calibration payload saved to `output_json`.
            [PT-BR] Dicionário completo de calibração salvo em `output_json`.
    """
    padrao_hsv, padrao_exg, morph_params, grid_cfg = obter_parametros_padrao(config_path)
    val_records = carregar_registros_val_calibracao(manifest_csv, treino_dir)

    cached_samples: List[dict] = []
    for rec in val_records:
        img = cv2.imread(str(rec["jpg_path"]), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Erro ao ler imagem de calibração: '{rec['jpg_path']}'")
        h, w = img.shape[:2]
        crop_mask = _rasterize_crop_from_json(rec["json_path"], h, w)

        # [EN] Downscale large images to max side for fast grid search while preserving aspect ratio | [PT-BR] Reduz imagens grandes preservando proporção para acelerar a busca em grade
        scale = min(1.0, float(escala_max_lado) / float(max(h, w)))
        if scale < 1.0:
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            img_eval = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            crop_eval = (
                cv2.resize(crop_mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
                > 0
            )
        else:
            img_eval = img
            crop_eval = crop_mask

        ref_eval = None
        if ref_v_dir is not None:
            ref_path = ref_v_dir / f"{rec['image_id']}.png"
            if ref_path.is_file():
                ref_raw = cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE) > 0
                if ref_raw.shape != crop_eval.shape:
                    ref_raw = (
                        cv2.resize(
                            ref_raw.astype(np.uint8),
                            (crop_eval.shape[1], crop_eval.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
                        > 0
                    )
                ref_eval = ref_raw

        hsv_eval = cv2.cvtColor(img_eval, cv2.COLOR_BGR2HSV)
        b = img_eval[:, :, 0].astype(np.float32)
        g = img_eval[:, :, 1].astype(np.float32)
        r = img_eval[:, :, 2].astype(np.float32)
        exg_eval = 2.0 * g - r - b

        cached_samples.append(
            {
                "image_id": rec["image_id"],
                "img": img_eval,
                "hsv": hsv_eval,
                "exg": exg_eval,
                "crop": crop_eval,
                "ref_v": ref_eval,
                # [EN] Scale area_minima_px quadratically with linear resize factor | [PT-BR] Escala area_minima_px quadraticamente conforme o fator linear de redimensionamento
                "morph_scaled": ParametrosMorfologia(
                    kernel_formato=morph_params.kernel_formato,
                    kernel_tamanho=morph_params.kernel_tamanho,
                    abertura_iteracoes=morph_params.abertura_iteracoes,
                    fechamento_iteracoes=morph_params.fechamento_iteracoes,
                    area_minima_px=max(1, int(round(morph_params.area_minima_px * (scale ** 2)))),
                    aplicar_em_cultura=morph_params.aplicar_em_cultura,
                    aplicar_em_invasora=morph_params.aplicar_em_invasora,
                ),
            }
        )

    # -------------------------------------------------------------------------
    # [EN] HSV Grid Search | [PT-BR] Busca em grade HSV
    # -------------------------------------------------------------------------
    hsv_grid = grid_cfg.get("hsv", {})
    h_mins = [int(v) for v in hsv_grid.get("h_min", [20, 25, 30, 35])]
    h_maxs = [int(v) for v in hsv_grid.get("h_max", [85, 90, 95, 100])]
    s_mins = [int(v) for v in hsv_grid.get("s_min", [25, 35, 40, 50, 60])]
    v_mins = [int(v) for v in hsv_grid.get("v_min", [25, 35, 40, 50])]

    best_hsv_entry: dict | None = None
    for h_min in h_mins:
        for h_max in h_maxs:
            # [EN] Skip inverted or empty hue intervals | [PT-BR] Ignora intervalos de matiz invertidos ou vazios
            if h_min >= h_max:
                continue
            for s_min in s_mins:
                for v_min in v_mins:
                    cand = ParametrosHSV(
                        h_min=h_min,
                        h_max=h_max,
                        s_min=s_min,
                        s_max=padrao_hsv.s_max,
                        v_min=v_min,
                        v_max=padrao_hsv.v_max,
                    )
                    metrics_list: List[Dict[str, float]] = []
                    for sample in cached_samples:
                        v_raw = (
                            cv2.inRange(
                                sample["hsv"],
                                (cand.h_min, cand.s_min, cand.v_min),
                                (cand.h_max, cand.s_max, cand.v_max),
                            )
                            > 0
                        )
                        if sample["ref_v"] is not None:
                            metrics_list.append(_avaliar_contra_referencia(v_raw, sample["ref_v"]))
                        else:
                            metrics_list.append(
                                _avaliar_candidato_v_sem_ref(
                                    sample["img"],
                                    sample["hsv"],
                                    sample["exg"],
                                    sample["crop"],
                                    v_raw,
                                    sample["morph_scaled"],
                                )
                            )
                    mean_metrics = {
                        k: round(float(np.mean([m[k] for m in metrics_list])), 6)
                        for k in metrics_list[0]
                    }
                    if best_hsv_entry is None or mean_metrics["score"] > best_hsv_entry["metricas"]["score"]:
                        best_hsv_entry = {
                            "parametros": asdict(cand),
                            "metricas": mean_metrics,
                        }

    # -------------------------------------------------------------------------
    # [EN] Excess Green (ExG) Grid Search | [PT-BR] Busca em grade ExG
    # -------------------------------------------------------------------------
    exg_grid = grid_cfg.get("exg", {})
    exg_thresholds = [float(v) for v in exg_grid.get("limiar", [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0])]
    best_exg_entry: dict | None = None
    for limiar in exg_thresholds:
        cand_exg = ParametrosExG(limiar=limiar)
        metrics_list = []
        for sample in cached_samples:
            v_raw = sample["exg"] > limiar
            if sample["ref_v"] is not None:
                metrics_list.append(_avaliar_contra_referencia(v_raw, sample["ref_v"]))
            else:
                metrics_list.append(
                    _avaliar_candidato_v_sem_ref(
                        sample["img"],
                        sample["hsv"],
                        sample["exg"],
                        sample["crop"],
                        v_raw,
                        sample["morph_scaled"],
                    )
                )
        mean_metrics = {
            k: round(float(np.mean([m[k] for m in metrics_list])), 6)
            for k in metrics_list[0]
        }
        if best_exg_entry is None or mean_metrics["score"] > best_exg_entry["metricas"]["score"]:
            best_exg_entry = {
                "parametros": asdict(cand_exg),
                "metricas": mean_metrics,
            }

    assert best_hsv_entry is not None and best_exg_entry is not None

    # [EN] Cross-method agreement IoU between best HSV and best ExG on val_calibracao | [PT-BR] Concordância entre melhor HSV e melhor ExG em val_calibracao
    best_hsv_p = ParametrosHSV(**best_hsv_entry["parametros"])
    best_exg_p = ParametrosExG(**best_exg_entry["parametros"])
    ious_hsv_exg: List[float] = []
    for sample in cached_samples:
        vh = (
            cv2.inRange(
                sample["hsv"],
                (best_hsv_p.h_min, best_hsv_p.s_min, best_hsv_p.v_min),
                (best_hsv_p.h_max, best_hsv_p.s_max, best_hsv_p.v_max),
            )
            > 0
        )
        ve = sample["exg"] > best_exg_p.limiar
        ious_hsv_exg.append(_avaliar_contra_referencia(vh, ve)["iou"])

    payload = {
        "gerado_em_utc": datetime.now(timezone.utc).isoformat(),
        "subconjunto_utilizado": "val_calibracao",
        "n_imagens_calibracao": len(cached_samples),
        "image_ids_calibracao": [s["image_id"] for s in cached_samples],
        "modo_referencia_externa": any(s["ref_v"] is not None for s in cached_samples),
        "escala_max_lado_calibracao": escala_max_lado,
        "hsv_padrao": asdict(padrao_hsv),
        "exg_padrao": asdict(padrao_exg),
        "hsv_calibrado": best_hsv_entry["parametros"],
        "metricas_hsv_calibrado": best_hsv_entry["metricas"],
        "exg_calibrado": best_exg_entry["parametros"],
        "metricas_exg_calibrado": best_exg_entry["metricas"],
        "concordancia_hsv_vs_exg_iou_medio": round(float(np.mean(ious_hsv_exg)), 6),
        "morfologia": asdict(morph_params),
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return payload


def carregar_parametros_calibrados(
    calibration_json: Path = DEFAULT_CALIBRATION_JSON,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> Tuple[ParametrosHSV, ParametrosExG, ParametrosMorfologia]:
    """
    [EN] Load calibrated `V` parameters from JSON, falling back to YAML defaults.

    [PT-BR] Carrega parâmetros calibrados de `V` (ou recorre aos padrões do YAML se não calibrado).

    Args / Parâmetros:
        calibration_json (Path):
            [EN] Path to `parametros_v_calibrados.json`.
            [PT-BR] Caminho para `parametros_v_calibrados.json`.
        config_path (Path):
            [EN] Path to `config_experimento.yaml` for fallback defaults.
            [PT-BR] Caminho para `config_experimento.yaml` para padrões de fallback.

    Returns / Retorno:
        Tuple[ParametrosHSV, ParametrosExG, ParametrosMorfologia]:
            [EN] Frozen parameters `(params_hsv, params_exg, morph_params)`.
            [PT-BR] Parâmetros congelados `(params_hsv, params_exg, morph_params)`.
    """
    padrao_hsv, padrao_exg, morph_params, _ = obter_parametros_padrao(config_path)
    if calibration_json.is_file():
        with calibration_json.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if "hsv_calibrado" in data:
            padrao_hsv = ParametrosHSV(**data["hsv_calibrado"])
        if "exg_calibrado" in data:
            padrao_exg = ParametrosExG(**data["exg_calibrado"])
        if "morfologia" in data:
            morph_params = ParametrosMorfologia(**data["morfologia"])
    return padrao_hsv, padrao_exg, morph_params


# =============================================================================
# [EN] Command-Line Interface | [PT-BR] Interface de Linha de Comando (CLI)
# =============================================================================

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """
    [EN] Parse CLI subcommands (`calibrar` and `aplicar`).

    [PT-BR] Analisa subcomandos de linha de comando (`calibrar` e `aplicar`).

    Args / Parâmetros:
        argv (Sequence[str] | None):
            [EN] Optional argument list for programmatic invocation.
            [PT-BR] Lista opcional de argumentos para invocação programática.

    Returns / Retorno:
        argparse.Namespace:
            [EN] Parsed CLI configuration namespace.
            [PT-BR] Namespace de configuração CLI analisado.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Calibração da máscara de vegetação V (em val_calibracao) e execução da "
            "exclusão semântica M_invasora = V - M_cultura."
        )
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    # [EN] Subcommand: calibrar (strictly val_calibracao) | [PT-BR] Subcomando: calibrar (estritamente val_calibracao)
    p_cal = sub.add_parser(
        "calibrar",
        help="Calibra limiares de HSV e ExG estritamente em val_calibracao.",
    )
    p_cal.add_argument(
        "--manifest-csv",
        type=Path,
        default=PROJECT_ROOT / "Sumpatiens_70_30" / "manifest_split_70_30.csv",
    )
    p_cal.add_argument(
        "--treino-dir",
        type=Path,
        default=PROJECT_ROOT / "Sumpatiens_70_30" / "treino_70",
    )
    p_cal.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_CALIBRATION_JSON,
    )
    p_cal.add_argument(
        "--config-yaml",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
    )
    p_cal.add_argument(
        "--ref-v-dir",
        type=Path,
        default=None,
        help="Diretório opcional com máscaras binárias V_ref (<image_id>.png) para val_calibracao.",
    )

    # [EN] Subcommand: aplicar (semantic exclusion batch run) | [PT-BR] Subcomando: aplicar (exclusão semântica em lote)
    p_apply = sub.add_parser(
        "aplicar",
        help="Aplica M_invasora = V - M_cultura sobre máscaras de cultura preditas ou gold.",
    )
    p_apply.add_argument("--images-dir", type=Path, required=True)
    p_apply.add_argument("--crop-masks-dir", type=Path, required=True)
    p_apply.add_argument("--output-dir", type=Path, required=True)
    p_apply.add_argument(
        "--metodo-v",
        choices=("hsv", "exg", "hsv_and_exg", "hsv_or_exg", "sam31_texto"),
        default="hsv",
    )
    p_apply.add_argument(
        "--external-v-dir",
        type=Path,
        default=None,
        help="Diretório com máscaras V pré-computadas (<image_id>.png) para metodo-v=sam31_texto.",
    )
    p_apply.add_argument("--calibration-json", type=Path, default=DEFAULT_CALIBRATION_JSON)
    p_apply.add_argument("--config-yaml", type=Path, default=DEFAULT_CONFIG_PATH)

    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """
    [EN] Main CLI entry point dispatching `calibrar` or `aplicar`.

    [PT-BR] Ponto de entrada principal despachando `calibrar` ou `aplicar`.

    Args / Parâmetros:
        argv (Sequence[str] | None):
            [EN] Optional CLI argument list.
            [PT-BR] Lista opcional de argumentos CLI.

    Returns / Retorno:
        int:
            [EN] Process exit code (`0` on success, `1` on unknown command).
            [PT-BR] Código de saída do processo (`0` em sucesso, `1` se comando desconhecido).
    """
    args = parse_args(argv)
    if args.comando == "calibrar":
        resultado = calibrar_v_em_val_calibracao(
            manifest_csv=args.manifest_csv,
            treino_dir=args.treino_dir,
            output_json=args.output_json,
            config_path=args.config_yaml,
            ref_v_dir=args.ref_v_dir,
        )
        print(
            f"Calibração concluída em val_calibracao (n={resultado['n_imagens_calibracao']}) -> "
            f"{format_portable_path(args.output_json)}"
        )
        print(f"  - HSV calibrado : {resultado['hsv_calibrado']} | score={resultado['metricas_hsv_calibrado']['score']}")
        print(f"  - ExG calibrado : {resultado['exg_calibrado']} | score={resultado['metricas_exg_calibrado']['score']}")
        return 0

    if args.comando == "aplicar":
        params_hsv, params_exg, morph_params = carregar_parametros_calibrados(
            calibration_json=args.calibration_json,
            config_path=args.config_yaml,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        weed_dir = args.output_dir / "mascaras_invasora"
        v_dir = args.output_dir / "mascaras_vegetacao_v"
        weed_dir.mkdir(parents=True, exist_ok=True)
        v_dir.mkdir(parents=True, exist_ok=True)

        mask_files = sorted(args.crop_masks_dir.glob("*.png"))
        rows: List[dict] = []
        for mask_path in mask_files:
            # [EN] Strip trailing `_mask` suffix when matching source image stems | [PT-BR] Remove sufixo `_mask` ao casar com o nome base da imagem original
            raw_stem = mask_path.stem
            stem = raw_stem[:-5] if raw_stem.endswith("_mask") else raw_stem
            img_path = None
            for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
                cand = args.images_dir / f"{stem}{ext}"
                if cand.is_file():
                    img_path = cand
                    break
            if img_path is None:
                raise FileNotFoundError(f"Imagem não encontrada para máscara '{mask_path.name}'.")

            image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            crop_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
            ext_v = None
            if args.metodo_v == "sam31_texto":
                if args.external_v_dir is None:
                    raise ValueError("--external-v-dir é obrigatório para --metodo-v sam31_texto.")
                ext_candidates = [
                    args.external_v_dir / f"{stem}_V_sam31.png",
                    args.external_v_dir / f"{stem}.png",
                ]
                ext_path = next((p for p in ext_candidates if p.is_file()), None)
                if ext_path is None:
                    raise FileNotFoundError(
                        f"Máscara V externa ausente para '{stem}' em '{args.external_v_dir}'."
                    )
                ext_v = cv2.imread(str(ext_path), cv2.IMREAD_GRAYSCALE) > 0

            res = executar_exclusao_em_imagem(
                image_bgr=image_bgr,
                mascara_cultura=crop_mask,
                metodo_v=args.metodo_v,
                params_hsv=params_hsv,
                params_exg=params_exg,
                mascara_v_externa=ext_v,
                morph_params=morph_params,
            )
            cv2.imwrite(str(weed_dir / f"{stem}.png"), (res.mascara_invasora.astype(np.uint8) * 255))
            cv2.imwrite(str(v_dir / f"{stem}.png"), (res.mascara_vegetacao.astype(np.uint8) * 255))
            rows.append(
                {
                    "image_id": stem,
                    "metodo_v": res.metodo_v,
                    "area_total_px": res.area_total_px,
                    "area_vegetacao_px": res.area_vegetacao_px,
                    "area_cultura_px": res.area_cultura_px,
                    "area_invasora_px": res.area_invasora_px,
                    "densidade_invasora_pct": round(res.densidade_invasora_pct, 4),
                }
            )

        csv_out = args.output_dir / "resumo_exclusao_semantica.csv"
        with csv_out.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "image_id",
                    "metodo_v",
                    "area_total_px",
                    "area_vegetacao_px",
                    "area_cultura_px",
                    "area_invasora_px",
                    "densidade_invasora_pct",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

        print(f"Exclusão semântica aplicada em {len(rows)} imagens -> {format_portable_path(args.output_dir)}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
