#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[EN] SunPatiens Image Categorization by Invasive Green-Area Density (Semantic Exclusion).
[PT-BR] Categorização de Imagens SunPatiens por Densidade de Área Verde Invasora (Exclusão Semântica).

================================================================================
METADATA / METADADOS
================================================================================
Authors / Autores : <PREENCHER AUTORES>
Repository DOI    : <DEFINIR DOI>
Dataverse DOI     : <DEFINIR DATAVERSE DOI>
License / Licença : MIT (Code)
================================================================================

[EN] SCIENTIFIC OBJECTIVE
-------------------------
This script quantifies and stratifies invasive vegetation (weed) density in
overhead/field RGB images of SunPatiens (*Impatiens* sp.) crops annotated with
LabelMe polygon JSON files. Because weeds share spectral similarity with crop
foliage in RGB imagery, direct color thresholding confounds crop and weed
pixels. This module implements a deterministic *semantic exclusion* operator
that subtracts the manually annotated crop canopy mask from the segmented green
vegetation mask before computing pixel-wise invasive area density.

The resulting discrete difficulty strata (``baixa``, ``media``, ``alta``) are
used to:
  1. Characterize the benchmark dataset distribution in the manuscript
     (Materials & Methods / Dataset Characterization section).
  2. Provide reproducible stratification labels for the 70/30 train-test split
     and few-shot support selection (``preparar_splits_e_fewshot.py``).
  3. Enable stratified evaluation across weed-pressure regimes (low, medium,
     and high occlusion/infestation levels).

[EN] MANUSCRIPT MAPPING & MATHEMATICAL FORMULATION
--------------------------------------------------
Corresponds to the Semantic Exclusion & Density Stratification equations in
the Materials and Methods section (Dataset Preparation & Difficulty Tiers):

  1. Crop Canopy Mask (polygon rasterization of label ``sunpatiens``):
         M_crop(y, x) = 1  if (x, y) lies inside any annotated polygon, else 0.
  2. Green Vegetation Segmentation (primary HSV space, OpenCV scale):
         H in [25, 95], S in [40, 255], V in [40, 255]
         M_green^{HSV}(y, x) = 1  if HSV(y, x) in [HSV_LOWER, HSV_UPPER], else 0.
     Secondary audit index — Excess Green (ExG, Woebbecke et al., 1995):
         ExG(y, x) = 2 * G(y, x) - R(y, x) - B(y, x)
         M_green^{ExG}(y, x) = 1  if ExG(y, x) > 25.0, else 0.
  3. Semantic Exclusion (invasive vegetation mask):
         M_weed = M_green AND (NOT M_crop)
  4. Invasive Green-Area Density (% of total image pixels):
         D_weed (%) = ( sum_{y,x} M_weed(y, x) / (H * W) ) * 100
  5. Fixed-Threshold Stratification (default ``low=3.0%``, ``high=7.0%``):
         categoria = "baixa"  if D_weed < 3.0%
         categoria = "media"  if 3.0% <= D_weed <= 7.0%
         categoria = "alta"   if D_weed > 7.0%

[EN] INPUTS / OUTPUTS
---------------------
Inputs:
  - ``--input-dir`` (default: ``./ImagensSumpatiens``): directory containing
    paired RGB images (``.jpg``/``.jpeg``/``.png``) and LabelMe JSON annotations
    with ``shape_type == "polygon"`` and ``label == "sunpatiens"``.
Outputs (written under ``--output-dir``, default: ``./Sumpatiens categorizada``):
  - ``baixa/``, ``media/``, ``alta/``: copied image + JSON pairs per category
    (original input directory is never modified).
  - ``relatorio_categorizacao_densidade_verde.csv``: per-image metrics table
    encoded in UTF-8 with BOM (``utf-8-sig``) for spreadsheet compatibility.
  - ``resumo_estatistico_categorias.json``: descriptive statistics (n, %, mean,
    sample SD, median, IQR, min, max) plus full run parameters and UTC timestamp.

[EN] CLI EXAMPLES
-----------------
  # Default run using HSV primary metric and 3.0% / 7.0% thresholds:
  python fontes/categorizar_densidade_verde.py

  # Explicit paths and ExG metric:
  python fontes/categorizar_densidade_verde.py \\
      --input-dir ImagensSumpatiens \\
      --output-dir "Sumpatiens categorizada" \\
      --low-threshold 3.0 \\
      --high-threshold 7.0 \\
      --method exg

--------------------------------------------------------------------------------

[PT-BR] OBJETIVO CIENTÍFICO
---------------------------
Este script quantifica e estratifica a densidade de vegetação invasora (plantas
daninhas) em imagens RGB da cultura SunPatiens (*Impatiens* sp.) acompanhadas
de anotações poligonais no formato LabelMe JSON. Como plantas daninhas e a
cultura apresentam forte sobreposição espectral no espaço RGB, a limiarização
direta por cor confunde pixels da cultura e das invasoras. Este módulo aplica
um operador determinístico de *exclusão semântica* que subtrai a máscara do
dossel anotado da cultura antes de calcular a densidade percentual de área verde
invasora.

Os estratos discretos resultantes (``baixa``, ``media``, ``alta``) são usados para:
  1. Caracterizar a distribuição do conjunto de dados no manuscrito (Materiais
     e Métodos / Caracterização do Dataset).
  2. Fornecer rótulos reprodutíveis de estratificação para a divisão 70/30 e
     amostragem few-shot (``preparar_splits_e_fewshot.py``).
  3. Permitir avaliação estratificada por regime de infestação/dificuldade.

[PT-BR] MAPEAMENTO NO MANUSCRITO E FORMULAÇÃO MATEMÁTICA
--------------------------------------------------------
Corresponde às equações de Exclusão Semântica e Estratificação de Densidade na
seção de Materiais e Métodos (Preparação do Dataset e Níveis de Dificuldade):

  1. Máscara da Cultura (rasterização dos polígonos com rótulo ``sunpatiens``):
         M_crop(y, x) = 1  se (x, y) pertence a algum polígono anotado, senão 0.
  2. Segmentação de Vegetação Verde (primária no espaço HSV, escala OpenCV):
         H in [25, 95], S in [40, 255], V in [40, 255]
         M_green^{HSV}(y, x) = 1  se HSV(y, x) in [HSV_LOWER, HSV_UPPER], senão 0.
     Índice secundário de auditoria — Excess Green (ExG, Woebbecke et al., 1995):
         ExG(y, x) = 2 * G(y, x) - R(y, x) - B(y, x)
         M_green^{ExG}(y, x) = 1  se ExG(y, x) > 25.0, senão 0.
  3. Exclusão Semântica (máscara de vegetação invasora):
         M_weed = M_green AND (NOT M_crop)
  4. Densidade Percentual de Área Verde Invasora:
         D_invasora (%) = ( sum_{y,x} M_weed(y, x) / (H * W) ) * 100
  5. Classificação em Três Estratos Fixos (padrão ``low=3.0%``, ``high=7.0%``):
         categoria = "baixa"  se D_invasora < 3.0%
         categoria = "media"  se 3.0% <= D_invasora <= 7.0%
         categoria = "alta"   se D_invasora > 7.0%

[PT-BR] ENTRADAS / SAÍDAS
-------------------------
Entradas:
  - ``--input-dir`` (padrão: ``./ImagensSumpatiens``): diretório contendo pares
    de imagens RGB (``.jpg``/``.jpeg``/``.png``) e JSONs LabelMe com
    ``shape_type == "polygon"`` e ``label == "sunpatiens"``.
Saídas (gravadas em ``--output-dir``, padrão: ``./Sumpatiens categorizada``):
  - ``baixa/``, ``media/``, ``alta/``: cópias dos pares imagem + JSON por
    categoria (o diretório de entrada nunca é alterado).
  - ``relatorio_categorizacao_densidade_verde.csv``: métricas individuais por
    imagem em UTF-8 com BOM (``utf-8-sig``) para compatibilidade com planilhas.
  - ``resumo_estatistico_categorias.json``: estatísticas descritivas (n, %,
    média, DP amostral, mediana, IQR, mín., máx.), parâmetros e carimbo UTC.

[PT-BR] EXEMPLOS DE USO (CLI)
-----------------------------
  # Execução padrão usando métrica primária HSV e limiares 3.0% / 7.0%:
  python fontes/categorizar_densidade_verde.py

  # Caminhos explícitos e métrica secundária ExG:
  python fontes/categorizar_densidade_verde.py \\
      --input-dir ImagensSumpatiens \\
      --output-dir "Sumpatiens categorizada" \\
      --low-threshold 3.0 \\
      --high-threshold 7.0 \\
      --method exg
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np


# ==============================================================================
# [EN] GLOBAL CONSTANTS & SEGMENTATION HYPERPARAMETERS
# [PT-BR] CONSTANTES GLOBAIS E HIPERPARÂMETROS DE SEGMENTAÇÃO
# ==============================================================================

# [EN] Repository root resolved relative to this script (fontes/ -> root) for portable paths.
# [PT-BR] Raiz do repositório resolvida relativamente ao script (fontes/ -> raiz) para caminhos portáteis.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# [EN] Canonical ordered weed-density strata used across folders, CSV, and JSON reports.
# [PT-BR] Estratos canônicos e ordenados de densidade invasora usados em pastas, CSV e JSON.
CATEGORIES: Tuple[str, ...] = ("baixa", "media", "alta")

# [EN] OpenCV HSV bounds (H: 0-179, S: 0-255, V: 0-255) capturing chlorophyll-rich foliage.
#      H in [25, 95] spans yellow-green to blue-green; S, V >= 40 suppress gray soil and dark shadows.
# [PT-BR] Limites HSV no OpenCV (H: 0-179, S: 0-255, V: 0-255) para folhagem rica em clorofila.
#         H em [25, 95] cobre verde-amarelado a verde-azulado; S, V >= 40 suprimem solo cinza e sombras.
HSV_LOWER: Tuple[int, int, int] = (25, 40, 40)
HSV_UPPER: Tuple[int, int, int] = (95, 255, 255)

# [EN] Excess Green threshold (ExG = 2*G - R - B > 25.0) used as a secondary audit metric.
# [PT-BR] Limiar do índice Excess Green (ExG = 2*G - R - B > 25.0) usado como métrica secundária de auditoria.
EXG_THRESHOLD: float = 25.0


# ==============================================================================
# [EN] DATA STRUCTURES
# [PT-BR] ESTRUTURAS DE DADOS
# ==============================================================================

@dataclass(frozen=True)
class ImageDensityRecord:
    """
    [EN] Immutable per-image container storing geometry, vegetation densities,
    and assigned weed-pressure category.

    Frozen dataclass guarantees audit integrity: once computed, per-image metrics
    cannot be silently mutated between CSV export, JSON summarization, and console
    reporting.

    Attributes:
        image_id: Stem identifier shared by the image and JSON annotation.
        filename_jpg: Source image filename (basename only).
        filename_json: Source LabelMe annotation filename (basename only).
        width: Image width in pixels (``W``).
        height: Image height in pixels (``H``).
        num_polygons_sunpatiens: Count of valid ``sunpatiens`` crop polygons.
        crop_area_pct: Percentage of pixels covered by ``M_crop``.
        total_green_hsv_pct: Percentage of pixels covered by ``M_green^{HSV}`` before exclusion.
        weed_green_hsv_pct: Percentage of pixels covered by ``M_weed^{HSV} = M_green^{HSV} & ~M_crop``.
        weed_green_exg_pct: Percentage of pixels covered by ``M_weed^{ExG} = M_green^{ExG} & ~M_crop``.
        categoria: Assigned density stratum (``"baixa"``, ``"media"``, or ``"alta"``).

    [PT-BR] Contêiner imutável por imagem armazenando geometria, densidades de
    vegetação e categoria atribuída de pressão de plantas daninhas.

    A dataclass congelada (``frozen=True``) garante integridade de auditoria:
    após o cálculo, as métricas não podem ser alteradas acidentalmente entre a
    exportação CSV, o resumo JSON e a exibição no console.

    Atributos:
        image_id: Identificador base compartilhado entre imagem e JSON.
        filename_jpg: Nome do arquivo de imagem de origem (apenas basename).
        filename_json: Nome do arquivo JSON LabelMe de origem (apenas basename).
        width: Largura da imagem em pixels (``W``).
        height: Altura da imagem em pixels (``H``).
        num_polygons_sunpatiens: Quantidade de polígonos válidos ``sunpatiens``.
        crop_area_pct: Percentual de pixels cobertos por ``M_crop``.
        total_green_hsv_pct: Percentual de pixels de ``M_green^{HSV}`` antes da exclusão.
        weed_green_hsv_pct: Percentual de pixels de ``M_weed^{HSV} = M_green^{HSV} & ~M_crop``.
        weed_green_exg_pct: Percentual de pixels de ``M_weed^{ExG} = M_green^{ExG} & ~M_crop``.
        categoria: Estrato atribuído (``"baixa"``, ``"media"`` ou ``"alta"``).
    """

    image_id: str
    filename_jpg: str
    filename_json: str
    width: int
    height: int
    num_polygons_sunpatiens: int
    crop_area_pct: float
    total_green_hsv_pct: float
    weed_green_hsv_pct: float
    weed_green_exg_pct: float
    categoria: str


# ==============================================================================
# [EN] PATH UTILITIES & CLI PARSING
# [PT-BR] UTILITÁRIOS DE CAMINHO E ANÁLISE DE ARGUMENTOS (CLI)
# ==============================================================================

def format_portable_path(path: Path, base_dir: Path = PROJECT_ROOT) -> str:
    """
    [EN] Convert a filesystem path into a portable POSIX-style relative path
    anchored at ``base_dir`` so serialized JSON manifests remain reproducible
    across operating systems and clone locations.

    Args:
        path: Target file or directory path to serialize.
        base_dir: Reference root directory (defaults to ``PROJECT_ROOT``).

    Returns:
        POSIX relative path string if computable; otherwise the basename.

    [PT-BR] Converte um caminho do sistema de arquivos em caminho relativo no
    padrão POSIX ancorado em ``base_dir``, garantindo portabilidade dos manifestos
    JSON entre sistemas operacionais e diferentes diretórios de clonagem.

    Parâmetros:
        path: Caminho de arquivo ou diretório a ser serializado.
        base_dir: Diretório raiz de referência (padrão: ``PROJECT_ROOT``).

    Retorno:
        String POSIX relativa quando possível; caso contrário, apenas o basename.
    """
    resolved = path.resolve()
    try:
        return resolved.relative_to(base_dir).as_posix()
    except ValueError:
        # [EN] Fallback for sibling paths outside base_dir (e.g., external data dirs).
        # [PT-BR] Fallback para caminhos externos a base_dir (ex.: diretórios de dados externos).
        try:
            return Path(os.path.relpath(resolved, base_dir)).as_posix()
        except ValueError:
            # [EN] Cross-drive fallback on Windows where os.path.relpath raises ValueError.
            # [PT-BR] Fallback para unidades de disco distintas no Windows onde relpath gera ValueError.
            return resolved.name


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """
    [EN] Parse command-line arguments configuring input/output paths, density
    thresholds, and the primary green-vegetation segmentation metric.

    Args:
        argv: Optional sequence of CLI arguments (uses ``sys.argv[1:]`` if ``None``).

    Returns:
        Populated ``argparse.Namespace`` with validated CLI options.

    [PT-BR] Analisa os argumentos de linha de comando que configuram diretórios
    de entrada/saída, limiares de densidade e a métrica primária de segmentação.

    Parâmetros:
        argv: Sequência opcional de argumentos (usa ``sys.argv[1:]`` se ``None``).

    Retorno:
        Objeto ``argparse.Namespace`` preenchido com as opções da execução.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Categoriza imagens e anotações JSON de SunPatiens em baixa, média e alta "
            "densidade de área verde invasora por exclusão semântica."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "ImagensSumpatiens",
        help="Diretório de entrada contendo os pares .jpg e .json (padrão: ./ImagensSumpatiens).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "Sumpatiens categorizada",
        help="Diretório de saída para as pastas baixa, media e alta (padrão: ./Sumpatiens categorizada).",
    )
    parser.add_argument(
        "--low-threshold",
        type=float,
        default=3.0,
        help="Limiar superior exclusivo (%) para categoria 'baixa' (padrão: 3.0).",
    )
    parser.add_argument(
        "--high-threshold",
        type=float,
        default=7.0,
        help="Limiar superior inclusivo (%) para categoria 'media' (padrão: 7.0).",
    )
    parser.add_argument(
        "--method",
        choices=("hsv", "exg"),
        default="hsv",
        help="Métrica de segmentação verde utilizada na classificação (padrão: hsv).",
    )
    return parser.parse_args(argv)


# ==============================================================================
# [EN] IMAGE RESOLUTION, MASK RASTERIZATION & COLOR SEGMENTATION
# [PT-BR] RESOLUÇÃO DE IMAGEM, RASTERIZAÇÃO DE MÁSCARA E SEGMENTAÇÃO POR COR
# ==============================================================================

def resolve_image_path(json_path: Path, annotation: dict) -> Path:
    """
    [EN] Locate and verify the RGB image file corresponding to a LabelMe JSON
    annotation. Checks ``annotation["imagePath"]`` (basename only, avoiding
    stale machine-specific paths) followed by common raster extensions.

    Args:
        json_path: Path to the LabelMe ``.json`` annotation file.
        annotation: Parsed JSON dictionary for the annotation.

    Returns:
        Existing ``Path`` pointing to the matching image file.

    Raises:
        FileNotFoundError: If no candidate image exists in ``json_path.parent``.

    [PT-BR] Localiza e valida o arquivo de imagem RGB correspondente a um JSON
    LabelMe. Verifica primeiro ``annotation["imagePath"]`` (apenas basename,
    evitando caminhos antigos de outra máquina) e depois extensões comuns.

    Parâmetros:
        json_path: Caminho do arquivo de anotação ``.json`` LabelMe.
        annotation: Dicionário JSON já carregado da anotação.

    Retorno:
        ``Path`` existente apontando para a imagem correspondente.

    Exceções:
        FileNotFoundError: Se nenhum candidato for encontrado em ``json_path.parent``.
    """
    image_rel = annotation.get("imagePath")
    candidates: List[Path] = []
    # [EN] Strip any embedded directory prefix to keep lookup local and portable.
    # [PT-BR] Remove qualquer prefixo de diretório embutido para manter a busca local e portátil.
    if isinstance(image_rel, str) and image_rel.strip():
        candidates.append(json_path.parent / Path(image_rel).name)
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        candidates.append(json_path.with_suffix(ext))

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"Imagem correspondente não encontrada para a anotação '{json_path.name}'."
    )


def build_crop_mask(
    shapes: Sequence[dict], height: int, width: int, json_name: str
) -> Tuple[np.ndarray, int]:
    """
    [EN] Rasterize all annotated ``sunpatiens`` crop polygons into a binary
    boolean canopy mask ``M_crop`` of shape ``(height, width)``.

    Strict validation enforces dataset purity: unexpected labels, non-polygon
    shapes, or degenerate polygons (< 3 vertices) raise ``ValueError`` rather
    than being silently skipped.

    Args:
        shapes: Sequence of LabelMe shape dictionaries from ``annotation["shapes"]``.
        height: Expected image height ``H`` in pixels.
        width: Expected image width ``W`` in pixels.
        json_name: Annotation filename used for contextual error messages.

    Returns:
        Tuple ``(crop_mask_bool, num_polygons)`` where ``crop_mask_bool`` is a
        ``bool`` array (``True`` = crop canopy pixel) and ``num_polygons`` is
        the number of rasterized polygons.

    Raises:
        ValueError: If any shape has an unexpected label, type, or < 3 points.

    [PT-BR] Rasteriza todos os polígonos anotados da cultura ``sunpatiens`` em
    uma máscara booleana binária do dossel ``M_crop`` de forma ``(height, width)``.

    A validação estrita garante a integridade do dataset: rótulos inesperados,
    formas não poligonais ou polígonos degenerados (< 3 vértices) disparam
    ``ValueError`` em vez de serem ignorados silenciosamente.

    Parâmetros:
        shapes: Sequência de dicionários de formas do campo ``annotation["shapes"]``.
        height: Altura esperada da imagem ``H`` em pixels.
        width: Largura esperada da imagem ``W`` em pixels.
        json_name: Nome do JSON usado em mensagens de erro contextualizadas.

    Retorno:
        Tupla ``(crop_mask_bool, num_polygons)`` com máscara ``bool``
        (``True`` = pixel da cultura) e contagem de polígonos rasterizados.

    Exceções:
        ValueError: Se alguma forma tiver rótulo/tipo inválido ou < 3 pontos.
    """
    mask_crop = np.zeros((height, width), dtype=np.uint8)
    num_polygons = 0

    for shape in shapes:
        # [EN] Guard: reject any annotation class other than the target crop.
        # [PT-BR] Guarda: rejeita qualquer classe diferente da cultura alvo.
        label = str(shape.get("label", "")).strip().lower()
        if label != "sunpatiens":
            raise ValueError(
                f"Rótulo inesperado '{shape.get('label')}' encontrado em '{json_name}'."
            )
        # [EN] Guard: only polygonal contours are valid for pixel-level exclusion.
        # [PT-BR] Guarda: apenas contornos poligonais são válidos para exclusão em nível de pixel.
        shape_type = str(shape.get("shape_type", "")).strip().lower()
        if shape_type != "polygon":
            raise ValueError(
                f"Tipo de forma inesperado '{shape.get('shape_type')}' em '{json_name}'."
            )
        points = shape.get("points", [])
        if len(points) < 3:
            raise ValueError(
                f"Polígono com menos de 3 pontos em '{json_name}'."
            )

        # [EN] Round floating-point LabelMe vertices to nearest integer pixel before fillPoly.
        # [PT-BR] Arredonda vértices em ponto flutuante do LabelMe ao pixel inteiro mais próximo.
        pts_arr = np.round(np.asarray(points, dtype=np.float64)).astype(np.int32)
        cv2.fillPoly(mask_crop, [pts_arr], 255)
        num_polygons += 1

    return mask_crop > 0, num_polygons


def compute_green_masks(image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    [EN] Segment green vegetation pixels using both the primary HSV filter and
    the secondary Excess Green (ExG) spectral index for cross-method auditing.

    Mathematical definition:
        - HSV mask: ``H in [25, 95], S in [40, 255], V in [40, 255]``
        - ExG mask: ``(2.0 * G - R - B) > 25.0`` (computed in ``float32`` to
          prevent ``uint8`` wrap-around/overflow)

    Args:
        image_bgr: Input color image in OpenCV BGR channel ordering (``H x W x 3``).

    Returns:
        Tuple ``(green_hsv, green_exg)`` of boolean arrays matching ``(H, W)``.

    [PT-BR] Segmenta pixels de vegetação verde utilizando o filtro primário HSV
    e o índice espectral secundário Excess Green (ExG) para auditoria cruzada.

    Definição matemática:
        - Máscara HSV: ``H in [25, 95], S in [40, 255], V in [40, 255]``
        - Máscara ExG: ``(2.0 * G - R - B) > 25.0`` (calculada em ``float32``
          para evitar overflow/wrap-around de ``uint8``)

    Parâmetros:
        image_bgr: Imagem colorida de entrada em ordem de canais BGR do OpenCV (``H x W x 3``).

    Retorno:
        Tupla ``(green_hsv, green_exg)`` de matrizes booleanas com forma ``(H, W)``.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    green_hsv = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER) > 0

    # [EN] Cast BGR channels to float32 before ExG arithmetic to avoid unsigned underflow.
    # [PT-BR] Converte canais BGR para float32 antes da aritmética ExG para evitar underflow sem sinal.
    b = image_bgr[:, :, 0].astype(np.float32)
    g = image_bgr[:, :, 1].astype(np.float32)
    r = image_bgr[:, :, 2].astype(np.float32)
    exg = (2.0 * g - r - b) > EXG_THRESHOLD

    return green_hsv, exg


# ==============================================================================
# [EN] CLASSIFICATION, OUTPUT PREPARATION & STATISTICAL REPORTING
# [PT-BR] CLASSIFICAÇÃO, PREPARAÇÃO DE SAÍDA E RELATÓRIOS ESTATÍSTICOS
# ==============================================================================

def classify_density(value_pct: float, low_threshold: float, high_threshold: float) -> str:
    """
    [EN] Map a continuous invasive green-area density percentage to one of the
    three ordered difficulty strata.

    Boundary convention:
        - ``baixa``: ``value_pct < low_threshold`` (exclusive upper bound)
        - ``media``: ``low_threshold <= value_pct <= high_threshold`` (closed interval)
        - ``alta``:  ``value_pct > high_threshold`` (exclusive lower bound)

    Args:
        value_pct: Invasive green-area density in percent (0.0 to 100.0).
        low_threshold: Upper exclusive bound for ``"baixa"``.
        high_threshold: Upper inclusive bound for ``"media"``.

    Returns:
        Category string: ``"baixa"``, ``"media"``, or ``"alta"``.

    [PT-BR] Mapeia a densidade percentual contínua de área verde invasora para
    um dos três estratos ordenados de dificuldade.

    Convenção de fronteiras:
        - ``baixa``: ``value_pct < low_threshold`` (limite superior exclusivo)
        - ``media``: ``low_threshold <= value_pct <= high_threshold`` (intervalo fechado)
        - ``alta``:  ``value_pct > high_threshold`` (limite inferior exclusivo)

    Parâmetros:
        value_pct: Densidade percentual de área verde invasora (0.0 a 100.0).
        low_threshold: Limite superior exclusivo para ``"baixa"``.
        high_threshold: Limite superior inclusivo para ``"media"``.

    Retorno:
        String da categoria: ``"baixa"``, ``"media"`` ou ``"alta"``.
    """
    if value_pct < low_threshold:
        return "baixa"
    if value_pct <= high_threshold:
        return "media"
    return "alta"


def prepare_output_directories(output_dir: Path) -> Dict[str, Path]:
    """
    [EN] Ensure the output root and category subfolders exist, removing stale
    files inside each category directory so repeated runs remain idempotent.

    Args:
        output_dir: Root directory where categorized folders will be populated.

    Returns:
        Mapping ``{category_name: category_directory_path}``.

    [PT-BR] Garante a existência do diretório raiz e das subpastas de categoria,
    removendo arquivos antigos de cada subpasta para manter execuções idempotentes.

    Parâmetros:
        output_dir: Diretório raiz onde as pastas categorizadas serão criadas.

    Retorno:
        Dicionário ``{nome_categoria: caminho_subpasta}``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    category_dirs: Dict[str, Path] = {}

    for category in CATEGORIES:
        cat_dir = output_dir / category
        if cat_dir.exists():
            # [EN] Remove only regular files from prior runs to avoid leftover cross-category duplicates.
            # [PT-BR] Remove apenas arquivos regulares de execuções anteriores para evitar duplicatas residuais.
            for existing in cat_dir.iterdir():
                if existing.is_file():
                    existing.unlink()
        else:
            cat_dir.mkdir(parents=True, exist_ok=True)
        category_dirs[category] = cat_dir

    return category_dirs


def compute_descriptive_stats(values: Sequence[float], total_dataset: int) -> Dict[str, float | int]:
    """
    [EN] Compute parametric and non-parametric descriptive statistics for a
    subset of density measurements. Sample standard deviation uses Bessel's
    correction (``ddof=1``) when ``n > 1``; returns ``0.0`` when ``n <= 1``.

    Args:
        values: Numeric sequence of percentage values for a stratum or full dataset.
        total_dataset: Total number of images in the dataset (for relative percentage).

    Returns:
        Dictionary with keys ``n``, ``percentual_dataset``, ``media``,
        ``desvio_padrao``, ``mediana``, ``iqr``, ``min``, and ``max``.

    [PT-BR] Calcula estatísticas descritivas paramétricas e não paramétricas para
    um subconjunto de densidades. O desvio-padrão amostral usa correção de Bessel
    (``ddof=1``) quando ``n > 1``; retorna ``0.0`` quando ``n <= 1``.

    Parâmetros:
        values: Sequência numérica de valores percentuais de um estrato ou dataset.
        total_dataset: Total de imagens no dataset (para cálculo do percentual relativo).

    Retorno:
        Dicionário com ``n``, ``percentual_dataset``, ``media``, ``desvio_padrao``,
        ``mediana``, ``iqr``, ``min`` e ``max``.
    """
    n = len(values)
    # [EN] Edge case: empty stratum returns zeroed stats instead of raising on percentile/min/max.
    # [PT-BR] Caso de borda: estrato vazio retorna estatísticas zeradas sem erro em percentil/mín./máx.
    if n == 0:
        return {
            "n": 0,
            "percentual_dataset": 0.0,
            "media": 0.0,
            "desvio_padrao": 0.0,
            "mediana": 0.0,
            "iqr": 0.0,
            "min": 0.0,
            "max": 0.0,
        }

    arr = np.asarray(values, dtype=np.float64)
    q25, median, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    # [EN] Guard against division by zero in sample SD when a stratum contains a single image.
    # [PT-BR] Guarda contra divisão por zero no DP amostral quando há apenas uma imagem no estrato.
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    return {
        "n": int(n),
        "percentual_dataset": round((n / total_dataset) * 100.0, 2) if total_dataset else 0.0,
        "media": round(float(np.mean(arr)), 4),
        "desvio_padrao": round(std_val, 4),
        "mediana": round(float(median), 4),
        "iqr": round(float(q75 - q25), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def write_csv_report(records: Sequence[ImageDensityRecord], csv_path: Path) -> None:
    """
    [EN] Write the per-image density report as a UTF-8 with BOM CSV file
    (``utf-8-sig``) formatted to 4 decimal places for percentage metrics.

    Args:
        records: Ordered sequence of ``ImageDensityRecord`` objects.
        csv_path: Destination CSV file path.

    Returns:
        ``None``.

    [PT-BR] Grava o relatório detalhado por imagem em arquivo CSV com codificação
    UTF-8 com BOM (``utf-8-sig``) e 4 casas decimais para métricas percentuais.

    Parâmetros:
        records: Sequência ordenada de objetos ``ImageDensityRecord``.
        csv_path: Caminho de destino do arquivo CSV.

    Retorno:
        ``None``.
    """
    fieldnames = [
        "image_id",
        "filename_jpg",
        "filename_json",
        "width",
        "height",
        "num_polygons_sunpatiens",
        "crop_area_pct",
        "total_green_hsv_pct",
        "weed_green_hsv_pct",
        "weed_green_exg_pct",
        "categoria",
    ]
    # [EN] Use utf-8-sig + newline="" for lossless Excel import and RFC 4180 line endings.
    # [PT-BR] Usa utf-8-sig + newline="" para abertura correta no Excel e quebras RFC 4180.
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "image_id": rec.image_id,
                    "filename_jpg": rec.filename_jpg,
                    "filename_json": rec.filename_json,
                    "width": rec.width,
                    "height": rec.height,
                    "num_polygons_sunpatiens": rec.num_polygons_sunpatiens,
                    "crop_area_pct": f"{rec.crop_area_pct:.4f}",
                    "total_green_hsv_pct": f"{rec.total_green_hsv_pct:.4f}",
                    "weed_green_hsv_pct": f"{rec.weed_green_hsv_pct:.4f}",
                    "weed_green_exg_pct": f"{rec.weed_green_exg_pct:.4f}",
                    "categoria": rec.categoria,
                }
            )


def write_summary_json(
    records: Sequence[ImageDensityRecord],
    summary_path: Path,
    args: argparse.Namespace,
) -> dict:
    """
    [EN] Serialize execution parameters, portable paths, UTC timestamp, global
    metrics, and per-category descriptive statistics (primary metric, ExG audit
    metric, and crop canopy coverage) to a JSON file.

    Args:
        records: Processed ``ImageDensityRecord`` sequence.
        summary_path: Destination JSON file path.
        args: Parsed CLI arguments documenting run provenance.

    Returns:
        The summary dictionary written to disk.

    [PT-BR] Serializa em JSON os parâmetros de execução, caminhos portáteis,
    carimbo UTC, métricas globais e estatísticas descritivas por categoria
    (métrica primária, auditoria ExG e área de cobertura da cultura).

    Parâmetros:
        records: Sequência de registros ``ImageDensityRecord`` processados.
        summary_path: Caminho de destino do arquivo JSON.
        args: Argumentos CLI analisados documentando a proveniência da execução.

    Retorno:
        Dicionário de resumo gravado em disco.
    """
    total_n = len(records)
    metric_attr = "weed_green_hsv_pct" if args.method == "hsv" else "weed_green_exg_pct"

    by_category: Dict[str, dict] = {}
    for category in CATEGORIES:
        cat_records = [r for r in records if r.categoria == category]
        primary_vals = [getattr(r, metric_attr) for r in cat_records]
        exg_vals = [r.weed_green_exg_pct for r in cat_records]
        crop_vals = [r.crop_area_pct for r in cat_records]
        by_category[category] = {
            **compute_descriptive_stats(primary_vals, total_n),
            "weed_green_exg_pct": compute_descriptive_stats(exg_vals, total_n),
            "crop_area_pct": compute_descriptive_stats(crop_vals, total_n),
        }

    summary = {
        "gerado_em_utc": datetime.now(timezone.utc).isoformat(),
        "parametros": {
            "input_dir": format_portable_path(args.input_dir),
            "output_dir": format_portable_path(args.output_dir),
            "method": args.method,
            "low_threshold_pct": args.low_threshold,
            "high_threshold_pct": args.high_threshold,
            "hsv_lower": list(HSV_LOWER),
            "hsv_upper": list(HSV_UPPER),
            "exg_threshold": EXG_THRESHOLD,
        },
        "total_imagens": total_n,
        "global_weed_pct": compute_descriptive_stats(
            [getattr(r, metric_attr) for r in records], total_n
        ),
        "categorias": by_category,
    }

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    return summary


# ==============================================================================
# [EN] CORE PIPELINE & ENTRY POINT
# [PT-BR] PIPELINE PRINCIPAL E PONTO DE ENTRADA
# ==============================================================================

def process_dataset(args: argparse.Namespace) -> Tuple[List[ImageDensityRecord], dict]:
    """
    [EN] Execute the full semantic-exclusion categorization pipeline:
      1. Validate input directory, threshold ordering, and JSON presence.
      2. For each sorted annotation file, load the matching image and verify
         dimension consistency against JSON metadata.
      3. Build ``M_crop``, ``M_green^{HSV}``, and ``M_green^{ExG}``, then apply
         semantic exclusion (``M_weed = M_green & ~M_crop``).
      4. Classify each pair, copy unmodified files (preserving metadata via
         ``shutil.copy2``) to the assigned stratum folder, and emit CSV/JSON reports.

    Args:
        args: Parsed CLI namespace from ``parse_args()``.

    Returns:
        Tuple ``(records, summary)`` with all per-image records and the JSON summary dict.

    Raises:
        FileNotFoundError: If ``args.input_dir`` does not exist.
        ValueError: If thresholds are inverted or image/JSON dimensions disagree.
        RuntimeError: If no JSON files exist or OpenCV fails to decode an image.

    [PT-BR] Executa o pipeline completo de categorização por exclusão semântica:
      1. Valida diretório de entrada, ordem dos limiares e existência de JSONs.
      2. Para cada anotação ordenada, carrega a imagem correspondente e valida a
         consistência de resolução frente aos metadados do JSON.
      3. Constrói ``M_crop``, ``M_green^{HSV}`` e ``M_green^{ExG}``, aplicando
         a exclusão semântica (``M_weed = M_green & ~M_crop``).
      4. Classifica cada par, copia os arquivos originais (preservando metadados
         via ``shutil.copy2``) para a pasta do estrato e grava os relatórios CSV/JSON.

    Parâmetros:
        args: Namespace CLI produzido por ``parse_args()``.

    Retorno:
        Tupla ``(records, summary)`` com todos os registros e o dicionário resumo JSON.

    Exceções:
        FileNotFoundError: Se ``args.input_dir`` não existir.
        ValueError: Se os limiares estiverem invertidos ou a resolução divergir.
        RuntimeError: Se não houver JSONs ou o OpenCV falhar ao decodificar uma imagem.
    """
    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Diretório de entrada não encontrado: '{args.input_dir}'")
    if args.low_threshold >= args.high_threshold:
        raise ValueError(
            f"Limiar inferior ({args.low_threshold}) deve ser menor que o superior ({args.high_threshold})."
        )

    # [EN] Sort filenames lexicographically for deterministic report row ordering.
    # [PT-BR] Ordena nomes lexicograficamente para ordem determinística das linhas do relatório.
    json_files = sorted(args.input_dir.glob("*.json"))
    if not json_files:
        raise RuntimeError(f"Nenhum arquivo .json encontrado em '{args.input_dir}'.")

    category_dirs = prepare_output_directories(args.output_dir)
    records: List[ImageDensityRecord] = []

    for json_path in json_files:
        with json_path.open("r", encoding="utf-8") as handle:
            annotation = json.load(handle)

        image_path = resolve_image_path(json_path, annotation)
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise RuntimeError(f"Falha ao ler a imagem via OpenCV: '{image_path}'")

        # [EN] Guard: verify image dimensions match LabelMe metadata to avoid misaligned masks.
        # [PT-BR] Guarda: verifica se a resolução da imagem coincide com o JSON para evitar máscaras desalinhadas.
        height, width = image_bgr.shape[:2]
        json_height = annotation.get("imageHeight")
        json_width = annotation.get("imageWidth")
        if (json_height is not None and int(json_height) != height) or (
            json_width is not None and int(json_width) != width
        ):
            raise ValueError(
                f"Divergência de resolução em '{json_path.name}': "
                f"imagem=({width}x{height}), json=({json_width}x{json_height})."
            )

        crop_mask, num_polygons = build_crop_mask(
            annotation.get("shapes", []), height, width, json_path.name
        )
        green_hsv_mask, green_exg_mask = compute_green_masks(image_bgr)

        # [EN] Semantic exclusion: M_weed = M_green AND (NOT M_crop) for both HSV and ExG.
        # [PT-BR] Exclusão semântica: M_weed = M_green AND (NOT M_crop) para HSV e ExG.
        weed_hsv_mask = green_hsv_mask & (~crop_mask)
        weed_exg_mask = green_exg_mask & (~crop_mask)

        # [EN] Boolean mean * 100.0 equals exact pixel percentage: (sum(M) / (H * W)) * 100.
        # [PT-BR] Média booleana * 100.0 equivale exatamente ao percentual de pixels: (sum(M) / (H * W)) * 100.
        crop_area_pct = float(crop_mask.mean() * 100.0)
        total_green_hsv_pct = float(green_hsv_mask.mean() * 100.0)
        weed_green_hsv_pct = float(weed_hsv_mask.mean() * 100.0)
        weed_green_exg_pct = float(weed_exg_mask.mean() * 100.0)

        target_metric = weed_green_hsv_pct if args.method == "hsv" else weed_green_exg_pct
        category = classify_density(target_metric, args.low_threshold, args.high_threshold)

        # [EN] Copy unmodified pairs preserving timestamps/metadata (non-destructive).
        # [PT-BR] Copia pares sem modificação preservando timestamps/metadados (operação não destrutiva).
        dest_dir = category_dirs[category]
        shutil.copy2(image_path, dest_dir / image_path.name)
        shutil.copy2(json_path, dest_dir / json_path.name)

        records.append(
            ImageDensityRecord(
                image_id=json_path.stem,
                filename_jpg=image_path.name,
                filename_json=json_path.name,
                width=width,
                height=height,
                num_polygons_sunpatiens=num_polygons,
                crop_area_pct=crop_area_pct,
                total_green_hsv_pct=total_green_hsv_pct,
                weed_green_hsv_pct=weed_green_hsv_pct,
                weed_green_exg_pct=weed_green_exg_pct,
                categoria=category,
            )
        )

    csv_path = args.output_dir / "relatorio_categorizacao_densidade_verde.csv"
    summary_path = args.output_dir / "resumo_estatistico_categorias.json"
    write_csv_report(records, csv_path)
    summary = write_summary_json(records, summary_path, args)
    return records, summary


def main(argv: Sequence[str] | None = None) -> int:
    """
    [EN] Command-line entry point: parses arguments, runs ``process_dataset``,
    and prints a human-readable stratified summary to stdout.

    Args:
        argv: Optional CLI argument list for programmatic invocation/testing.

    Returns:
        POSIX exit code (``0`` on success).

    [PT-BR] Ponto de entrada via linha de comando: analisa argumentos, executa
    ``process_dataset`` e imprime no console o resumo estratificado por categoria.

    Parâmetros:
        argv: Lista opcional de argumentos CLI para invocação programática/testes.

    Retorno:
        Código de saída POSIX (``0`` em caso de sucesso).
    """
    args = parse_args(argv)
    records, summary = process_dataset(args)

    print(f"Total de pares processados: {len(records)}")
    print(f"Diretório de saída: {format_portable_path(args.output_dir)}")
    print(f"Método primário: {args.method.upper()} | Limiares: < {args.low_threshold}% | {args.low_threshold}%-{args.high_threshold}% | > {args.high_threshold}%")
    for category in CATEGORIES:
        stats = summary["categorias"][category]
        print(
            f"  - {category.upper():5s}: n={stats['n']:3d} ({stats['percentual_dataset']:5.2f}%) | "
            f"média={stats['media']:.2f}% (dp={stats['desvio_padrao']:.2f}%) | "
            f"mediana={stats['mediana']:.2f}% (IQR={stats['iqr']:.2f}%) | "
            f"intervalo=[{stats['min']:.2f}%, {stats['max']:.2f}%]"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
