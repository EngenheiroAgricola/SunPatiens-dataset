#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
[EN] LabelMe Annotation Conversion to COCO Instance Segmentation, YOLO-seg,
     and Binary PNG Semantic Masks
[PT-BR] Conversão de Anotações Vetoriais LabelMe para COCO Instance Segmentation,
        YOLO-seg e Máscaras Semânticas Binárias PNG
===============================================================================

Metadata / Metadados:
    - Authors / Autores : <PREENCHER AUTORES>
    - Repository DOI    : <DEFINIR DOI>
    - Dataverse DOI     : <DEFINIR DATAVERSE DOI>
    - License / Licença : MIT (Code)

[EN] Scientific Objective:
    Deterministically converts vector polygon annotations in LabelMe JSON format
    produced for the SunPatiens (Impatiens x hybrida) weed-segmentation benchmark
    into three interoperable, ML-ready formats without altering annotation
    geometry or train/test partition boundaries:
      1. COCO Instance Segmentation JSON (`datasets_convertidos/coco/`)
      2. Ultralytics YOLO-seg `.txt` + `dataset.yaml` (`datasets_convertidos/yolo_seg/`)
      3. Binary semantic masks in PNG (`datasets_convertidos/masks_png/`)

    Full coverage of experimental partitions:
      - `Sumpatiens_70_30/`: `treino_efetivo`, `val_calibracao`, `treino_70`,
        `teste_30`, and stratified subsets `teste_30_por_categoria/{baixa,media,alta}`.
      - `Sumpatiens_FewShot/`: isolated single-plant crops (`_planta_unica`),
        original-resolution isolated scenes (`cena_isolada/`), and the 25
        multi-seed subsets (`seed_42..46 x K_01..K_20`) declared in
        `manifest_fewshot_seeds.json`.

    Manuscript Mapping:
      - Materials and Methods — Dataset Annotation, Partitioning & Format
        Standardization (full supervision 70/30 split, Group D infestation-density
        stratification, and multi-seed few-shot K-shot protocol).

    Mathematical Definitions:
      - Coordinate clamping (pixel domain [0, W-1] x [0, H-1]):
            x' = clip(x, 0, W - 1),   y' = clip(y, 0, H - 1)
      - Shoelace polygon area validation (OpenCV `contourArea`, float32):
            A(P) = 0.5 * |sum_i (x_i y_{i+1} - x_{i+1} y_i)| > 0
      - YOLO-seg normalized polygon coordinates in [0, 1]:
            x_norm = clip(x / max(1, W), 0, 1),  y_norm = clip(y / max(1, H), 0, 1)
      - COCO axis-aligned bounding box (xywh) from clamped vertices:
            bbox = [x_min, y_min, max(0, x_max - x_min), max(0, y_max - y_min)]
      - Binary mask rasterization (semantic crop mask M_crop):
            M_crop(y, x) = 255 if (y, x) in union_k fillPoly(round(P_k)), else 0
        (Note: this module exports vector polygons and dense uint8 PNG masks;
         compact C-order RLE serialization is not performed at this stage.)
      - All exported file paths are strictly POSIX-relative to `PROJECT_ROOT`
        to guarantee cross-platform reproducibility.

    Inputs:
      - `--split-dir`   : `Sumpatiens_70_30/` containing `manifest_split_70_30.csv`
                          plus `treino_70/`, `teste_30/`, and `teste_30_por_categoria/`.
      - `--fewshot-dir` : `Sumpatiens_FewShot/` containing `K_01..K_20/` and
                          `manifest_fewshot_seeds.json`.

    Outputs:
      - `datasets_convertidos/coco/**/*.json`
      - `datasets_convertidos/yolo_seg/**/*` (`images/`, `labels/`, `dataset.yaml`)
      - `datasets_convertidos/masks_png/**/*.png`
      - `datasets_convertidos/resumo_conversao.json`

    CLI Usage Examples:
      python fontes/conversao_formatos.py
      python fontes/conversao_formatos.py --split-dir Sumpatiens_70_30 \
          --fewshot-dir Sumpatiens_FewShot --output-dir datasets_convertidos
      python fontes/conversao_formatos.py --copy-images

[PT-BR] Objetivo Científico:
    Converte de forma determinística as anotações vetoriais de polígonos no
    formato LabelMe JSON produzidas para o benchmark de segmentação de plantas
    invasoras em SunPatiens (Impatiens x hybrida) em três formatos interoperáveis
    prontos para treinamento e avaliação, preservando integralmente a geometria
    anotada e as fronteiras entre partições:
      1. COCO Instance Segmentation JSON (`datasets_convertidos/coco/`)
      2. YOLO-seg `.txt` + `dataset.yaml` (`datasets_convertidos/yolo_seg/`)
      3. Máscaras semânticas binárias PNG (`datasets_convertidos/masks_png/`)

    Cobertura integral das partições experimentais:
      - `Sumpatiens_70_30/`: `treino_efetivo`, `val_calibracao`, `treino_70`,
        `teste_30` e subpastas estratificadas `teste_30_por_categoria/{baixa,media,alta}`.
      - `Sumpatiens_FewShot/`: recortes `_planta_unica`, cenas em resolução
        original `cena_isolada/` e os 25 subconjuntos `seed_42..46 x K_01..K_20`
        definidos em `manifest_fewshot_seeds.json`.

    Mapeamento no Manuscrito:
      - Materiais e Métodos — Anotação, Particionamento e Padronização de Formatos
        (split 70/30 supervisionado, estratificação do Grupo D por densidade de
        infestação e protocolo few-shot multi-semente).

    Definições Matemáticas:
      - Restrição (clipping) de vértices ao domínio da imagem [0, W-1] x [0, H-1]:
            x' = clip(x, 0, W - 1),   y' = clip(y, 0, H - 1)
      - Validação de área poligonal positiva via fórmula do cadarço (`cv2.contourArea`):
            A(P) = 0.5 * |sum_i (x_i y_{i+1} - x_{i+1} y_i)| > 0
      - Coordenadas normalizadas YOLO-seg em [0, 1]:
            x_norm = clip(x / max(1, W), 0, 1),  y_norm = clip(y / max(1, H), 0, 1)
      - Caixa delimitadora COCO (xywh) a partir dos vértices restringidos:
            bbox = [x_min, y_min, max(0, x_max - x_min), max(0, y_max - y_min)]
      - Rasterização binária (máscara semântica da cultura M_cultura):
            M_cultura(y, x) = 255 se (y, x) em união_k fillPoly(round(P_k)), senão 0
        (Nota: este módulo exporta polígonos vetoriais e máscaras densas uint8 PNG;
         codificação RLE compacta em ordem C não é aplicada nesta etapa.)
      - Todos os caminhos gravados nos artefatos de saída são estritamente POSIX
        relativos a `PROJECT_ROOT`, assegurando portabilidade entre ambientes.

    Entradas:
      - `--split-dir`   : `Sumpatiens_70_30/` contendo `manifest_split_70_30.csv`
                          e as subpastas `treino_70/`, `teste_30/` e
                          `teste_30_por_categoria/`.
      - `--fewshot-dir` : `Sumpatiens_FewShot/` contendo `K_01..K_20/` e
                          `manifest_fewshot_seeds.json`.

    Saídas:
      - `datasets_convertidos/coco/**/*.json`
      - `datasets_convertidos/yolo_seg/**/*` (`images/`, `labels/`, `dataset.yaml`)
      - `datasets_convertidos/masks_png/**/*.png`
      - `datasets_convertidos/resumo_conversao.json`

    Exemplos de Uso CLI:
      python fontes/conversao_formatos.py
      python fontes/conversao_formatos.py --split-dir Sumpatiens_70_30 \
          --fewshot-dir Sumpatiens_FewShot --output-dir datasets_convertidos
      python fontes/conversao_formatos.py --copy-images
"""

# [EN] Standard and third-party imports | [PT-BR] Importações padrão e de terceiros
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np


# =============================================================================
# [EN] Global Experimental Constants | [PT-BR] Constantes Experimentais Globais
# =============================================================================

# [EN] Repository root derived from `<root>/fontes/<script>.py` | [PT-BR] Raiz do repositório derivada de `<raiz>/fontes/<script>.py`
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
# [EN] Target foreground class name (crop canopy) | [PT-BR] Nome da classe alvo de primeiro plano (dossel da cultura)
CLASS_NAME: str = "sunpatiens"
# [EN] Stratified infestation-density categories (low, medium, high) | [PT-BR] Categorias estratificadas de densidade de infestação (baixa, média, alta)
CATEGORIES: Tuple[str, ...] = ("baixa", "media", "alta")
# [EN] Fixed random seeds for reproducible few-shot sampling | [PT-BR] Sementes aleatórias fixas para amostragem few-shot reprodutível
DEFAULT_SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
# [EN] Shot counts K evaluated in the few-shot learning curve | [PT-BR] Valores de K avaliados na curva de aprendizado few-shot
DEFAULT_K_VALUES: Tuple[int, ...] = (1, 3, 5, 10, 20)


# =============================================================================
# [EN] Path, Filesystem & LabelMe I/O Helpers
# [PT-BR] Utilitários de Caminhos, Sistema de Arquivos e E/S LabelMe
# =============================================================================

def format_portable_path(path: Path, base_dir: Path = PROJECT_ROOT) -> str:
    """
    [EN] Return a portable POSIX path relative to the repository root.

         Attempts `Path.relative_to` first; if `path` resides outside `base_dir`,
         falls back to `os.path.relpath`, and finally to the basename if paths lie
         on different drives (e.g., Windows cross-volume layouts).

    [PT-BR] Retorna caminho relativo POSIX portátil em relação à raiz do projeto.

            Tenta `Path.relative_to` primeiro; se `path` estiver fora de `base_dir`,
            recorre a `os.path.relpath` e, por fim, ao nome do arquivo caso estejam
            em unidades de disco distintas (ex.: volumes Windows diferentes).

    Args / Parâmetros:
        path (Path):
            [EN] Target file or directory path to normalize.
            [PT-BR] Caminho do arquivo ou diretório alvo a normalizar.
        base_dir (Path):
            [EN] Reference root directory (default: `PROJECT_ROOT`).
            [PT-BR] Diretório raiz de referência (padrão: `PROJECT_ROOT`).

    Returns / Retorno:
        str:
            [EN] Forward-slash POSIX relative path string (or filename fallback).
            [PT-BR] String de caminho relativo POSIX com barras `/` (ou nome do arquivo).
    """
    resolved = path.resolve()
    try:
        return resolved.relative_to(base_dir).as_posix()
    except ValueError:
        try:
            # [EN] Handle sibling directories outside base_dir | [PT-BR] Trata diretórios irmãos fora de base_dir
            return Path(os.path.relpath(resolved, base_dir)).as_posix()
        except ValueError:
            # [EN] Cross-drive fallback on Windows | [PT-BR] Fallback para discos diferentes no Windows
            return resolved.name


def link_or_copy_file(src: Path, dst: Path, force_copy: bool = False) -> None:
    """
    [EN] Create a hardlink (zero extra disk usage) with automatic fallback to copy.

         Hardlinks avoid duplicating high-resolution field imagery across the
         25+ YOLO-seg subsets while preserving identical byte-level content.

    [PT-BR] Cria hardlink (sem custo extra de disco) com fallback automático para cópia.

            Hardlinks evitam duplicar imagens de campo em alta resolução nos mais
            de 25 subconjuntos YOLO-seg, preservando conteúdo idêntico em bytes.

    Args / Parâmetros:
        src (Path):
            [EN] Existing source image path.
            [PT-BR] Caminho da imagem de origem existente.
        dst (Path):
            [EN] Destination image path to create or overwrite.
            [PT-BR] Caminho de destino a criar ou sobrescrever.
        force_copy (bool):
            [EN] When True, bypass hardlinking and perform a metadata-preserving copy.
            [PT-BR] Se True, ignora hardlink e executa cópia preservando metadados.

    Returns / Retorno:
        None
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if not force_copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            # [EN] Fallback when filesystem/volume rejects hardlinks | [PT-BR] Fallback quando o volume/FS não suporta hardlinks
            pass
    shutil.copy2(src, dst)


def load_labelme_json(json_path: Path) -> dict:
    """
    [EN] Load a vector annotation JSON file in LabelMe format (UTF-8).

    [PT-BR] Carrega um arquivo JSON de anotação vetorial no formato LabelMe (UTF-8).

    Args / Parâmetros:
        json_path (Path):
            [EN] Path to the `.json` LabelMe annotation file.
            [PT-BR] Caminho para o arquivo `.json` de anotação LabelMe.

    Returns / Retorno:
        dict:
            [EN] Parsed LabelMe dictionary containing `shapes`, `imagePath`, and dimensions.
            [PT-BR] Dicionário LabelMe contendo `shapes`, `imagePath` e dimensões.
    """
    with json_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_image_from_labelme(json_path: Path, annotation: dict) -> Path:
    """
    [EN] Locate the image file paired with a LabelMe JSON in the same directory.

         Checks `Path(annotation['imagePath']).name` first, then probes common
         JPEG/PNG extensions (lowercase and uppercase) sharing the JSON stem.

    [PT-BR] Localiza a imagem correspondente ao JSON LabelMe no mesmo diretório.

            Verifica primeiro `Path(annotation['imagePath']).name` e em seguida
            testa extensões comuns JPEG/PNG (minúsculas e maiúsculas) com o mesmo stem.

    Args / Parâmetros:
        json_path (Path):
            [EN] Path to the LabelMe annotation JSON file.
            [PT-BR] Caminho do arquivo JSON LabelMe.
        annotation (dict):
            [EN] Parsed LabelMe dictionary.
            [PT-BR] Dicionário LabelMe já carregado.

    Returns / Retorno:
        Path:
            [EN] Resolved path to the matching image file.
            [PT-BR] Caminho resolvido para o arquivo de imagem correspondente.
    """
    image_rel = annotation.get("imagePath")
    candidates: List[Path] = []
    # [EN] Prioritize basename from imagePath to ignore stale absolute paths | [PT-BR] Prioriza o nome base de imagePath para ignorar caminhos absolutos antigos
    if isinstance(image_rel, str) and image_rel.strip():
        candidates.append(json_path.parent / Path(image_rel).name)
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        candidates.append(json_path.with_suffix(ext))

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Imagem correspondente não encontrada para '{format_portable_path(json_path)}'."
    )


# =============================================================================
# [EN] Polygon Extraction & Binary Mask Rasterization
# [PT-BR] Extração de Polígonos e Rasterização de Máscaras Binárias
# =============================================================================

def extract_polygons(
    annotation: dict,
    width: int,
    height: int,
    target_label: str = CLASS_NAME,
) -> List[np.ndarray]:
    """
    [EN] Extract, clamp, and validate target-class polygons within image bounds.

         Filters non-matching labels and non-polygon shapes, discards degenerate
         polygons with fewer than 3 vertices or non-positive shoelace area, and
         clamps coordinates to `[0, width - 1] x [0, height - 1]`.

    [PT-BR] Extrai e valida polígonos da classe alvo com coordenadas limitadas à imagem.

            Filtra rótulos distintos e geometrias não poligonais, descarta
            polígonos degenerados (< 3 vértices ou área não positiva) e limita
            as coordenadas ao domínio `[0, width - 1] x [0, height - 1]`.

    Args / Parâmetros:
        annotation (dict):
            [EN] Parsed LabelMe JSON dictionary.
            [PT-BR] Dicionário JSON LabelMe carregado.
        width (int):
            [EN] Image width in pixels.
            [PT-BR] Largura da imagem em pixels.
        height (int):
            [EN] Image height in pixels.
            [PT-BR] Altura da imagem em pixels.
        target_label (str):
            [EN] Case-insensitive target class name (default: `CLASS_NAME`).
            [PT-BR] Nome da classe alvo sem distinção de caixa (padrão: `CLASS_NAME`).

    Returns / Retorno:
        List[np.ndarray]:
            [EN] Valid polygons as `float64` arrays of shape `(N, 2)` in `(x, y)` order.
            [PT-BR] Lista de polígonos válidos `float64` de forma `(N, 2)` na ordem `(x, y)`.
    """
    polygons: List[np.ndarray] = []
    for shape in annotation.get("shapes", []):
        label = str(shape.get("label", "")).strip().lower()
        if label != target_label.lower():
            continue
        shape_type = str(shape.get("shape_type", "polygon")).strip().lower()
        if shape_type != "polygon":
            continue
        pts = np.asarray(shape.get("points", []), dtype=np.float64)
        # [EN] Reject malformed or degenerate polygons (< 3 vertices) | [PT-BR] Rejeita polígonos malformados ou degenerados (< 3 vértices)
        if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
            continue
        # [EN] Clamp coordinates strictly to valid pixel indices [0, W-1] x [0, H-1] | [PT-BR] Restringe coordenadas aos índices válidos de pixel [0, W-1] x [0, H-1]
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(width - 1))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(height - 1))
        # [EN] Shoelace area check prevents zero-area annotations in COCO/YOLO | [PT-BR] Checagem de área impede anotações nulas em COCO/YOLO
        area = float(cv2.contourArea(pts.astype(np.float32)))
        if area <= 0.0:
            continue
        polygons.append(pts)
    return polygons


def get_image_dimensions(annotation: dict, image_path: Path) -> Tuple[int, int]:
    """
    [EN] Retrieve `(width, height)` from LabelMe metadata or directly from disk.

         Preferring valid JSON metadata avoids decoding multi-megapixel images
         when dimensions are already recorded reliably.

    [PT-BR] Obtém `(largura, altura)` do JSON LabelMe ou diretamente da imagem.

            Priorizar metadados válidos do JSON evita decodificar imagens de
            vários megapixels quando as dimensões já estão registradas.

    Args / Parâmetros:
        annotation (dict):
            [EN] Parsed LabelMe annotation dictionary.
            [PT-BR] Dicionário de anotação LabelMe.
        image_path (Path):
            [EN] Path to the paired image file (fallback read via OpenCV).
            [PT-BR] Caminho da imagem correspondente (leitura fallback via OpenCV).

    Returns / Retorno:
        Tuple[int, int]:
            [EN] Image dimensions as `(width, height)` in pixels.
            [PT-BR] Dimensões da imagem como `(largura, altura)` em pixels.
    """
    w = annotation.get("imageWidth")
    h = annotation.get("imageHeight")
    if w is not None and h is not None and int(w) > 0 and int(h) > 0:
        return int(w), int(h)
    # [EN] Fallback: read raw image dimensions when JSON metadata is missing | [PT-BR] Fallback: lê dimensões da imagem se ausentes no JSON
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Não foi possível ler a imagem '{image_path}'.")
    height, width = img.shape[:2]
    return int(width), int(height)


def rasterize_polygons_binary(
    polygons: Sequence[np.ndarray], width: int, height: int
) -> np.ndarray:
    """
    [EN] Rasterize a sequence of polygons into a binary `uint8` mask ({0, 255}).

         Multiple instances are merged by union via sequential `cv2.fillPoly`
         calls onto a zero-initialized canvas of shape `(height, width)`.

    [PT-BR] Rasteriza lista de polígonos em máscara binária `uint8` ({0, 255}).

            Múltiplas instâncias são unidas por chamadas sequenciais a
            `cv2.fillPoly` sobre uma matriz nula de forma `(height, width)`.

    Args / Parâmetros:
        polygons (Sequence[np.ndarray]):
            [EN] Polygons with shape `(N, 2)` in `(x, y)` pixel coordinates.
            [PT-BR] Polígonos de forma `(N, 2)` em coordenadas de pixel `(x, y)`.
        width (int):
            [EN] Output mask width in pixels.
            [PT-BR] Largura da máscara de saída em pixels.
        height (int):
            [EN] Output mask height in pixels.
            [PT-BR] Altura da máscara de saída em pixels.

    Returns / Retorno:
        np.ndarray:
            [EN] Binary `uint8` mask of shape `(height, width)` with values 0 or 255.
            [PT-BR] Máscara binária `uint8` de forma `(height, width)` com valores 0 ou 255.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    for pts in polygons:
        # [EN] Round floating-point vertices to nearest integer pixel before filling | [PT-BR] Arredonda vértices float para o pixel inteiro mais próximo antes do preenchimento
        pts_int = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts_int], 255)
    return mask


def rasterize_labelme_to_mask(
    json_path: Path, target_label: str = CLASS_NAME
) -> Tuple[np.ndarray, int, int, int]:
    """
    [EN] Load a LabelMe JSON file and rasterize all target-class polygons.

    [PT-BR] Carrega um JSON LabelMe e retorna `(máscara_uint8, width, height, n_instancias)`.

    Args / Parâmetros:
        json_path (Path):
            [EN] Path to the LabelMe `.json` annotation file.
            [PT-BR] Caminho para o arquivo `.json` de anotação LabelMe.
        target_label (str):
            [EN] Target class name to rasterize (default: `CLASS_NAME`).
            [PT-BR] Nome da classe alvo a rasterizar (padrão: `CLASS_NAME`).

    Returns / Retorno:
        Tuple[np.ndarray, int, int, int]:
            [EN] Tuple `(mask_uint8, width, height, n_instances)`.
            [PT-BR] Tupla `(máscara_uint8, width, height, n_instancias)`.
    """
    annotation = load_labelme_json(json_path)
    image_path = resolve_image_from_labelme(json_path, annotation)
    width, height = get_image_dimensions(annotation, image_path)
    polygons = extract_polygons(annotation, width, height, target_label=target_label)
    mask = rasterize_polygons_binary(polygons, width, height)
    return mask, width, height, len(polygons)


# =============================================================================
# [EN] Format Writers: YOLO-seg & COCO Instance Segmentation
# [PT-BR] Escritores de Formato: YOLO-seg e COCO Instance Segmentation
# =============================================================================

def write_yolo_seg_label(
    polygons: Sequence[np.ndarray], width: int, height: int, txt_path: Path
) -> None:
    """
    [EN] Write a YOLO-seg label file (`.txt`) with normalized `[0, 1]` polygons.

         Each line encodes one instance as:
             `0 x1_norm y1_norm x2_norm y2_norm ... xN_norm yN_norm`
         where class index `0` corresponds to `sunpatiens`.

    [PT-BR] Grava arquivo de rótulo YOLO-seg (`.txt`) com polígonos normalizados `[0, 1]`.

            Cada linha codifica uma instância como:
                `0 x1_norm y1_norm x2_norm y2_norm ... xN_norm yN_norm`
            em que o índice de classe `0` corresponde a `sunpatiens`.

    Args / Parâmetros:
        polygons (Sequence[np.ndarray]):
            [EN] Validated polygons in pixel coordinates `(x, y)`.
            [PT-BR] Polígonos validados em coordenadas de pixel `(x, y)`.
        width (int):
            [EN] Image width in pixels (guarded against zero division).
            [PT-BR] Largura da imagem em pixels (protegida contra divisão por zero).
        height (int):
            [EN] Image height in pixels (guarded against zero division).
            [PT-BR] Altura da imagem em pixels (protegida contra divisão por zero).
        txt_path (Path):
            [EN] Destination `.txt` label path.
            [PT-BR] Caminho de destino do arquivo de rótulo `.txt`.

    Returns / Retorno:
        None
    """
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    # [EN] Guard denominators against degenerate zero dimensions | [PT-BR] Protege denominadores contra dimensões degeneradas iguais a zero
    w_f = float(max(1, width))
    h_f = float(max(1, height))
    for pts in polygons:
        coords: List[str] = []
        for x, y in pts:
            xn = min(max(float(x) / w_f, 0.0), 1.0)
            yn = min(max(float(y) / h_f, 0.0), 1.0)
            coords.append(f"{xn:.6f} {yn:.6f}")
        lines.append("0 " + " ".join(coords))
    txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_yolo_dataset_yaml(
    yaml_path: Path,
    dataset_root_rel: str,
    train_rel: str,
    val_rel: str,
    test_rel: str | None = None,
) -> None:
    """
    [EN] Write a YOLO-seg `dataset.yaml` manifest using strictly relative paths.

    [PT-BR] Grava arquivo `dataset.yaml` usando exclusivamente caminhos relativos.

    Args / Parâmetros:
        yaml_path (Path):
            [EN] Output path for `dataset.yaml`.
            [PT-BR] Caminho de saída para `dataset.yaml`.
        dataset_root_rel (str):
            [EN] Relative path to the YOLO-seg root directory.
            [PT-BR] Caminho relativo para o diretório raiz YOLO-seg.
        train_rel (str):
            [EN] Relative path to training images subdirectory.
            [PT-BR] Caminho relativo para o subdiretório de imagens de treino.
        val_rel (str):
            [EN] Relative path to validation/calibration images subdirectory.
            [PT-BR] Caminho relativo para o subdiretório de imagens de validação/calibração.
        test_rel (str | None):
            [EN] Optional relative path to test images subdirectory.
            [PT-BR] Caminho relativo opcional para o subdiretório de imagens de teste.

    Returns / Retorno:
        None
    """
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Dataset YOLO-seg SunPatiens (caminhos relativos à raiz do repositório)",
        f"path: {dataset_root_rel}",
        f"train: {train_rel}",
        f"val: {val_rel}",
    ]
    if test_rel:
        lines.append(f"test: {test_rel}")
    lines.extend(["names:", f"  0: {CLASS_NAME}"])
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def convert_pairs_to_coco(
    pairs: Sequence[Tuple[Path, Path, str]],
    output_json: Path,
    description: str,
    target_label: str = CLASS_NAME,
) -> dict:
    """
    [EN] Convert `(image_path, json_path, image_id)` pairs into COCO Instance Segmentation JSON.

         Writes `file_name` fields as POSIX paths relative to `PROJECT_ROOT`,
         computes polygon areas via `cv2.contourArea`, and stores flattened
         polygon segmentations (`iscrowd = 0`).

    [PT-BR] Converte uma lista de pares `(image_path, json_path, image_id)` para
            COCO Instance Segmentation JSON.

            Os campos `file_name` são gravados como caminhos POSIX relativos à
            raiz do repositório; as áreas são calculadas via `cv2.contourArea`
            e as segmentações armazenadas como polígonos planos (`iscrowd = 0`).

    Args / Parâmetros:
        pairs (Sequence[Tuple[Path, Path, str]]):
            [EN] Sequence of `(image_path, labelme_json_path, image_id_str)`.
            [PT-BR] Sequência de `(image_path, labelme_json_path, image_id_str)`.
        output_json (Path):
            [EN] Destination COCO `.json` file path.
            [PT-BR] Caminho de destino do arquivo COCO `.json`.
        description (str):
            [EN] Human-readable dataset description placed in `info.description`.
            [PT-BR] Descrição legível do conjunto gravada em `info.description`.
        target_label (str):
            [EN] Target foreground class name (default: `CLASS_NAME`).
            [PT-BR] Nome da classe alvo de primeiro plano (padrão: `CLASS_NAME`).

    Returns / Retorno:
        dict:
            [EN] Summary dictionary with keys `arquivo`, `n_imagens`, `n_instancias`.
            [PT-BR] Dicionário resumo com as chaves `arquivo`, `n_imagens`, `n_instancias`.
    """
    coco_images: List[dict] = []
    coco_annotations: List[dict] = []
    ann_id = 1

    for img_idx, (image_path, json_path, image_id_str) in enumerate(pairs, start=1):
        annotation = load_labelme_json(json_path)
        width, height = get_image_dimensions(annotation, image_path)
        polygons = extract_polygons(annotation, width, height, target_label=target_label)

        coco_images.append(
            {
                "id": img_idx,
                "file_name": format_portable_path(image_path),
                "width": width,
                "height": height,
                "image_id_str": image_id_str,
            }
        )

        for pts in polygons:
            # [EN] Compute tight axis-aligned bounding box [x, y, w, h] | [PT-BR] Calcula caixa delimitadora justa [x, y, w, h]
            xmin = float(np.min(pts[:, 0]))
            ymin = float(np.min(pts[:, 1]))
            xmax = float(np.max(pts[:, 0]))
            ymax = float(np.max(pts[:, 1]))
            bw = max(0.0, xmax - xmin)
            bh = max(0.0, ymax - ymin)
            area = float(cv2.contourArea(pts.astype(np.float32)))
            # [EN] Flatten vertices [x1, y1, x2, y2, ...] rounded to 0.01 px | [PT-BR] Achata vértices [x1, y1, x2, y2, ...] arredondados a 0.01 px
            seg_flat = [round(float(val), 2) for xy in pts for val in xy]
            if len(seg_flat) < 6 or area <= 0.0:
                continue

            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": 1,
                    "segmentation": [seg_flat],
                    "area": round(area, 2),
                    "bbox": [round(xmin, 2), round(ymin, 2), round(bw, 2), round(bh, 2)],
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco_payload = {
        "info": {
            "description": description,
            "version": "1.0",
            "year": 2026,
        },
        "licenses": [],
        "categories": [{"id": 1, "name": target_label, "supercategory": "plant"}],
        "images": coco_images,
        "annotations": coco_annotations,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(coco_payload, handle, indent=2, ensure_ascii=False)

    return {
        "arquivo": format_portable_path(output_json),
        "n_imagens": len(coco_images),
        "n_instancias": len(coco_annotations),
    }


def export_yolo_and_masks_for_pairs(
    pairs: Sequence[Tuple[Path, Path, str]],
    yolo_images_dir: Path,
    yolo_labels_dir: Path,
    masks_dir: Path | None,
    force_copy: bool = False,
    target_label: str = CLASS_NAME,
) -> dict:
    """
    [EN] Export YOLO-seg images (hardlink/copy), `.txt` labels, and optional PNG masks.

    [PT-BR] Gera imagens (hardlink/cópia) + labels YOLO-seg (`.txt`) + máscaras binárias PNG.

    Args / Parâmetros:
        pairs (Sequence[Tuple[Path, Path, str]]):
            [EN] Sequence of `(image_path, json_path, image_id_str)`.
            [PT-BR] Sequência de `(image_path, json_path, image_id_str)`.
        yolo_images_dir (Path):
            [EN] Output directory for YOLO-seg images.
            [PT-BR] Diretório de saída para imagens YOLO-seg.
        yolo_labels_dir (Path):
            [EN] Output directory for YOLO-seg `.txt` labels.
            [PT-BR] Diretório de saída para rótulos `.txt` YOLO-seg.
        masks_dir (Path | None):
            [EN] Optional output directory for binary PNG masks (`{image_id}.png`).
            [PT-BR] Diretório opcional de saída para máscaras PNG binárias (`{image_id}.png`).
        force_copy (bool):
            [EN] Force physical image copy instead of hardlinking.
            [PT-BR] Força cópia física da imagem em vez de hardlink.
        target_label (str):
            [EN] Target foreground class name (default: `CLASS_NAME`).
            [PT-BR] Nome da classe alvo de primeiro plano (padrão: `CLASS_NAME`).

    Returns / Retorno:
        dict:
            [EN] Conversion statistics with `n_imagens` and `n_instancias`.
            [PT-BR] Estatísticas de conversão contendo `n_imagens` e `n_instancias`.
    """
    yolo_images_dir.mkdir(parents=True, exist_ok=True)
    yolo_labels_dir.mkdir(parents=True, exist_ok=True)
    if masks_dir is not None:
        masks_dir.mkdir(parents=True, exist_ok=True)

    n_instances = 0
    for image_path, json_path, image_id_str in pairs:
        annotation = load_labelme_json(json_path)
        width, height = get_image_dimensions(annotation, image_path)
        polygons = extract_polygons(annotation, width, height, target_label=target_label)
        n_instances += len(polygons)

        dst_img = yolo_images_dir / image_path.name
        link_or_copy_file(image_path, dst_img, force_copy=force_copy)

        txt_name = image_path.with_suffix(".txt").name
        write_yolo_seg_label(polygons, width, height, yolo_labels_dir / txt_name)

        if masks_dir is not None:
            mask = rasterize_polygons_binary(polygons, width, height)
            cv2.imwrite(str(masks_dir / f"{image_id_str}.png"), mask)

    return {"n_imagens": len(pairs), "n_instancias": n_instances}


# =============================================================================
# [EN] Split Manifest Loading & Full Dataset Conversion Pipeline
# [PT-BR] Carregamento de Manifestos e Pipeline Completo de Conversão
# =============================================================================

def load_split_manifest(manifest_csv: Path) -> List[dict]:
    """
    [EN] Read the 70/30 split manifest CSV (`manifest_split_70_30.csv`).

    [PT-BR] Lê o manifesto CSV do split 70/30 (`manifest_split_70_30.csv`).

    Args / Parâmetros:
        manifest_csv (Path):
            [EN] Path to `manifest_split_70_30.csv` encoded in UTF-8 (with optional BOM).
            [PT-BR] Caminho para `manifest_split_70_30.csv` codificado em UTF-8 (com BOM opcional).

    Returns / Retorno:
        List[dict]:
            [EN] List of row dictionaries parsed by `csv.DictReader`.
            [PT-BR] Lista de dicionários representando as linhas do manifesto.
    """
    if not manifest_csv.is_file():
        raise FileNotFoundError(
            f"Manifesto '{format_portable_path(manifest_csv)}' não encontrado. "
            "Execute 'python fontes/preparar_splits_e_fewshot.py' primeiro."
        )
    # [EN] utf-8-sig handles optional Excel UTF-8 BOM automatically | [PT-BR] utf-8-sig trata automaticamente eventual BOM UTF-8 do Excel
    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def pairs_from_split_rows(
    rows: Iterable[dict], split_dir: Path
) -> List[Tuple[Path, Path, str]]:
    """
    [EN] Resolve `(jpg_path, json_path, image_id)` tuples from split manifest rows.

    [PT-BR] Constrói tuplas `(jpg_path, json_path, image_id)` a partir das linhas do manifesto.

    Args / Parâmetros:
        rows (Iterable[dict]):
            [EN] Filtered rows from `manifest_split_70_30.csv`.
            [PT-BR] Linhas filtradas de `manifest_split_70_30.csv`.
        split_dir (Path):
            [EN] Root directory containing `treino_70/` and `teste_30/`.
            [PT-BR] Diretório raiz contendo `treino_70/` e `teste_30/`.

    Returns / Retorno:
        List[Tuple[Path, Path, str]]:
            [EN] Verified `(image_path, json_path, image_id)` pairs.
            [PT-BR] Pares verificados `(image_path, json_path, image_id)`.
    """
    pairs: List[Tuple[Path, Path, str]] = []
    for row in rows:
        subdir = "treino_70" if row["split"].strip() == "treino_70" else "teste_30"
        base = split_dir / subdir
        jpg_path = base / row["filename_jpg"].strip()
        json_path = base / row["filename_json"].strip()
        if not jpg_path.is_file() or not json_path.is_file():
            raise FileNotFoundError(f"Par ausente em '{subdir}': {jpg_path.name}")
        pairs.append((jpg_path, json_path, row["image_id"].strip()))
    return pairs


def convert_all_datasets(
    split_dir: Path,
    fewshot_dir: Path,
    output_dir: Path,
    force_copy: bool = False,
) -> dict:
    """
    [EN] Orchestrate full conversion of `Sumpatiens_70_30` and `Sumpatiens_FewShot`.

         Rebuilds `output_dir` cleanly in four stages:
           1. Full-supervision 70/30 split (`treino_efetivo`, `val_calibracao`,
              `teste_30`, and combined `treino_70` COCO JSON).
           2. Group D stratified test sets (`baixa`, `media`, `alta`).
           3. Physical few-shot sets (`K_01..K_20`) for both `planta_unica`
              and `cena_isolada`.
           4. Multi-seed few-shot subsets (`seed_42..46 x K_01..K_20`) drawn
              strictly from `treino_efetivo` (preventing leakage from
              `val_calibracao` and `teste_30`).

    [PT-BR] Executa a conversão completa de `Sumpatiens_70_30` e `Sumpatiens_FewShot`.

            Reconstrói `output_dir` de forma limpa em quatro etapas:
              1. Split 70/30 supervisionado (`treino_efetivo`, `val_calibracao`,
                 `teste_30` e JSON COCO combinado `treino_70`).
              2. Conjuntos de teste estratificados do Grupo D (`baixa`, `media`, `alta`).
              3. Conjuntos físicos few-shot (`K_01..K_20`) para `planta_unica`
                 e `cena_isolada`.
              4. Subconjuntos few-shot multi-semente (`seed_42..46 x K_01..K_20`)
                 amostrados estritamente de `treino_efetivo` (evitando vazamento
                 de `val_calibracao` e `teste_30`).

    Args / Parâmetros:
        split_dir (Path):
            [EN] Root directory of the 70/30 split.
            [PT-BR] Diretório raiz do split 70/30.
        fewshot_dir (Path):
            [EN] Root directory of the few-shot dataset.
            [PT-BR] Diretório raiz do dataset few-shot.
        output_dir (Path):
            [EN] Destination directory for converted artifacts (recreated if existing).
            [PT-BR] Diretório de destino para artefatos convertidos (recriado se existir).
        force_copy (bool):
            [EN] Copy images physically instead of creating hardlinks.
            [PT-BR] Copia fisicamente as imagens em vez de criar hardlinks.

    Returns / Retorno:
        dict:
            [EN] Conversion summary persisted to `resumo_conversao.json`.
            [PT-BR] Resumo da conversão persistido em `resumo_conversao.json`.
    """
    # [EN] Clean output directory to avoid stale artifacts from prior runs | [PT-BR] Limpa diretório de saída para evitar artefatos obsoletos
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    coco_dir = output_dir / "coco"
    yolo_dir = output_dir / "yolo_seg"
    masks_dir = output_dir / "masks_png"

    # [EN] Partition manifest rows strictly by split and calibration subsplit | [PT-BR] Particiona linhas do manifesto estritamente por split e subsplit de calibração
    rows = load_split_manifest(split_dir / "manifest_split_70_30.csv")
    rows_treino_efetivo = [r for r in rows if r["subsplit_treino"].strip() == "treino_efetivo"]
    rows_val_calibracao = [r for r in rows if r["subsplit_treino"].strip() == "val_calibracao"]
    rows_treino_70 = [r for r in rows if r["split"].strip() == "treino_70"]
    rows_teste_30 = [r for r in rows if r["split"].strip() == "teste_30"]

    summary: Dict[str, dict] = {
        "coco": {},
        "yolo_seg": {},
        "masks_png": {},
    }

    # -------------------------------------------------------------------------
    # [EN] 1. 70/30 Split Conversion (full supervision + val_calibracao + teste_30)
    # [PT-BR] 1. Conversão do Split 70/30 (full supervision + val_calibracao + teste_30)
    # -------------------------------------------------------------------------
    full_subsets = {
        "treino_efetivo": pairs_from_split_rows(rows_treino_efetivo, split_dir),
        "val_calibracao": pairs_from_split_rows(rows_val_calibracao, split_dir),
        "teste_30": pairs_from_split_rows(rows_teste_30, split_dir),
    }

    for subset_name, pairs in full_subsets.items():
        summary["coco"][f"full_{subset_name}"] = convert_pairs_to_coco(
            pairs,
            coco_dir / "full_supervision" / f"{subset_name}.json",
            description=f"SunPatiens {subset_name} (COCO Instance Segmentation)",
        )
        stats = export_yolo_and_masks_for_pairs(
            pairs,
            yolo_dir / "full_supervision" / "images" / subset_name,
            yolo_dir / "full_supervision" / "labels" / subset_name,
            masks_dir / "full_supervision" / subset_name,
            force_copy=force_copy,
        )
        summary["yolo_seg"][f"full_{subset_name}"] = stats
        summary["masks_png"][f"full_{subset_name}"] = stats["n_imagens"]

    summary["coco"]["full_treino_70"] = convert_pairs_to_coco(
        pairs_from_split_rows(rows_treino_70, split_dir),
        coco_dir / "full_supervision" / "treino_70.json",
        description="SunPatiens treino_70 completo (COCO Instance Segmentation)",
    )

    yolo_root_rel = format_portable_path(yolo_dir)
    # [EN] Keep val_calibracao as validation and teste_30 strictly as held-out test | [PT-BR] Mantém val_calibracao como validação e teste_30 estritamente como teste final
    write_yolo_dataset_yaml(
        yolo_dir / "full_supervision" / "dataset.yaml",
        dataset_root_rel=yolo_root_rel,
        train_rel="full_supervision/images/treino_efetivo",
        val_rel="full_supervision/images/val_calibracao",
        test_rel="full_supervision/images/teste_30",
    )

    # -------------------------------------------------------------------------
    # [EN] 2. Stratified teste_30_por_categoria Conversion (Group D)
    # [PT-BR] 2. Conversão de teste_30_por_categoria (Grupo D)
    # -------------------------------------------------------------------------
    for cat in CATEGORIES:
        cat_rows = [r for r in rows_teste_30 if r["categoria"].strip().lower() == cat]
        cat_pairs: List[Tuple[Path, Path, str]] = []
        for r in cat_rows:
            cat_dir = split_dir / "teste_30_por_categoria" / cat
            cat_pairs.append(
                (
                    cat_dir / r["filename_jpg"].strip(),
                    cat_dir / r["filename_json"].strip(),
                    r["image_id"].strip(),
                )
            )
        summary["coco"][f"teste_30_{cat}"] = convert_pairs_to_coco(
            cat_pairs,
            coco_dir / "teste_30_por_categoria" / f"teste_30_{cat}.json",
            description=f"SunPatiens teste_30 categoria {cat}",
        )
        cat_stats = export_yolo_and_masks_for_pairs(
            cat_pairs,
            yolo_dir / "teste_30_por_categoria" / cat / "images" / "test",
            yolo_dir / "teste_30_por_categoria" / cat / "labels" / "test",
            masks_dir / "teste_30_por_categoria" / cat,
            force_copy=force_copy,
        )
        write_yolo_dataset_yaml(
            yolo_dir / "teste_30_por_categoria" / cat / "dataset.yaml",
            dataset_root_rel=yolo_root_rel,
            train_rel="full_supervision/images/treino_efetivo",
            val_rel="full_supervision/images/val_calibracao",
            test_rel=f"teste_30_por_categoria/{cat}/images/test",
        )
        summary["yolo_seg"][f"teste_30_{cat}"] = cat_stats
        summary["masks_png"][f"teste_30_{cat}"] = cat_stats["n_imagens"]

    # -------------------------------------------------------------------------
    # [EN] 3. Physical Few-Shot K_01..K_20 Conversion (planta_unica & cena_isolada)
    # [PT-BR] 3. Conversão física de Sumpatiens_FewShot/K_01..K_20 (planta_unica e cena_isolada)
    # -------------------------------------------------------------------------
    for k_val in DEFAULT_K_VALUES:
        k_tag = f"K_{k_val:02d}"
        k_dir = fewshot_dir / k_tag
        iso_dir = k_dir / "cena_isolada"
        if not k_dir.is_dir():
            continue

        single_pairs: List[Tuple[Path, Path, str]] = []
        for json_path in sorted(k_dir.glob("*_planta_unica.json")):
            ann = load_labelme_json(json_path)
            img_path = resolve_image_from_labelme(json_path, ann)
            single_pairs.append((img_path, json_path, json_path.stem))

        iso_pairs: List[Tuple[Path, Path, str]] = []
        if iso_dir.is_dir():
            for json_path in sorted(iso_dir.glob("*_cena_isolada.json")):
                ann = load_labelme_json(json_path)
                img_path = resolve_image_from_labelme(json_path, ann)
                iso_pairs.append((img_path, json_path, json_path.stem))

        summary["coco"][f"fewshot_planta_unica_{k_tag}"] = convert_pairs_to_coco(
            single_pairs,
            coco_dir / "fewshot_planta_unica" / f"{k_tag}.json",
            description=f"SunPatiens Few-Shot planta única {k_tag}",
        )
        sp_stats = export_yolo_and_masks_for_pairs(
            single_pairs,
            yolo_dir / "fewshot_planta_unica" / k_tag / "images" / "train",
            yolo_dir / "fewshot_planta_unica" / k_tag / "labels" / "train",
            masks_dir / "fewshot_planta_unica" / k_tag,
            force_copy=force_copy,
        )
        write_yolo_dataset_yaml(
            yolo_dir / "fewshot_planta_unica" / k_tag / "dataset.yaml",
            dataset_root_rel=yolo_root_rel,
            train_rel=f"fewshot_planta_unica/{k_tag}/images/train",
            val_rel="full_supervision/images/val_calibracao",
            test_rel="full_supervision/images/teste_30",
        )
        summary["yolo_seg"][f"fewshot_planta_unica_{k_tag}"] = sp_stats

        summary["coco"][f"fewshot_cena_isolada_{k_tag}"] = convert_pairs_to_coco(
            iso_pairs,
            coco_dir / "fewshot_cena_isolada" / f"{k_tag}.json",
            description=f"SunPatiens Few-Shot cena isolada {k_tag}",
        )
        iso_stats = export_yolo_and_masks_for_pairs(
            iso_pairs,
            yolo_dir / "fewshot_cena_isolada" / k_tag / "images" / "train",
            yolo_dir / "fewshot_cena_isolada" / k_tag / "labels" / "train",
            masks_dir / "fewshot_cena_isolada" / k_tag,
            force_copy=force_copy,
        )
        write_yolo_dataset_yaml(
            yolo_dir / "fewshot_cena_isolada" / k_tag / "dataset.yaml",
            dataset_root_rel=yolo_root_rel,
            train_rel=f"fewshot_cena_isolada/{k_tag}/images/train",
            val_rel="full_supervision/images/val_calibracao",
            test_rel="full_supervision/images/teste_30",
        )
        summary["yolo_seg"][f"fewshot_cena_isolada_{k_tag}"] = iso_stats

    # -------------------------------------------------------------------------
    # [EN] 4. Multi-Seed Few-Shot Subsets (seed_42..46 x K_01..K_20)
    # [PT-BR] 4. Conversão dos 25 subconjuntos multi-semente (seed_42..46 x K_01..K_20)
    # -------------------------------------------------------------------------
    seeds_manifest_path = fewshot_dir / "manifest_fewshot_seeds.json"
    if seeds_manifest_path.is_file():
        with seeds_manifest_path.open("r", encoding="utf-8") as handle:
            seeds_manifest = json.load(handle)

        # [EN] Leakage guard: lookup restricted strictly to treino_efetivo | [PT-BR] Proteção contra vazamento: índice restrito a treino_efetivo
        row_by_id = {r["image_id"].strip(): r for r in rows_treino_efetivo}
        amostragens = seeds_manifest.get("amostragens", {})
        for seed_key, k_dict in amostragens.items():
            for k_tag, image_ids in k_dict.items():
                seed_rows = [row_by_id[img_id] for img_id in image_ids]
                seed_pairs = pairs_from_split_rows(seed_rows, split_dir)

                summary["coco"][f"fewshot_{seed_key}_{k_tag}"] = convert_pairs_to_coco(
                    seed_pairs,
                    coco_dir / "fewshot_por_seed" / seed_key / f"{k_tag}.json",
                    description=f"SunPatiens Few-Shot {seed_key} {k_tag}",
                )
                # [EN] Masks omitted here because they match full_supervision PNGs | [PT-BR] Máscaras omitidas pois já existem em full_supervision
                seed_stats = export_yolo_and_masks_for_pairs(
                    seed_pairs,
                    yolo_dir / "fewshot_por_seed" / seed_key / k_tag / "images" / "train",
                    yolo_dir / "fewshot_por_seed" / seed_key / k_tag / "labels" / "train",
                    masks_dir=None,
                    force_copy=force_copy,
                )
                write_yolo_dataset_yaml(
                    yolo_dir / "fewshot_por_seed" / seed_key / k_tag / "dataset.yaml",
                    dataset_root_rel=yolo_root_rel,
                    train_rel=f"fewshot_por_seed/{seed_key}/{k_tag}/images/train",
                    val_rel="full_supervision/images/val_calibracao",
                    test_rel="full_supervision/images/teste_30",
                )
                summary["yolo_seg"][f"fewshot_{seed_key}_{k_tag}"] = seed_stats

    resumo_path = output_dir / "resumo_conversao.json"
    with resumo_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return summary


# =============================================================================
# [EN] Command-Line Interface | [PT-BR] Interface de Linha de Comando (CLI)
# =============================================================================

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """
    [EN] Parse command-line arguments for the dataset conversion CLI.

    [PT-BR] Analisa argumentos de linha de comando.

    Args / Parâmetros:
        argv (Sequence[str] | None):
            [EN] Optional argument list for programmatic invocation.
            [PT-BR] Lista opcional de argumentos para invocação programática.

    Returns / Retorno:
        argparse.Namespace:
            [EN] Parsed CLI configuration object.
            [PT-BR] Objeto de configuração CLI analisado.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Converte anotações LabelMe de Sumpatiens_70_30 e Sumpatiens_FewShot para "
            "COCO JSON, YOLO-seg (.txt + dataset.yaml) e máscaras binárias PNG."
        )
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=PROJECT_ROOT / "Sumpatiens_70_30",
        help="Diretório do split 70/30 (padrão: Sumpatiens_70_30).",
    )
    parser.add_argument(
        "--fewshot-dir",
        type=Path,
        default=PROJECT_ROOT / "Sumpatiens_FewShot",
        help="Diretório few-shot (padrão: Sumpatiens_FewShot).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets_convertidos",
        help="Diretório raiz de saída dos formatos convertidos (padrão: datasets_convertidos).",
    )
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Força cópia física das imagens no YOLO-seg em vez de hardlinks.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """
    [EN] Main CLI entry point executing the full conversion pipeline and reporting counts.

    [PT-BR] Ponto de entrada principal que executa a conversão completa e exibe contagens.

    Args / Parâmetros:
        argv (Sequence[str] | None):
            [EN] Optional CLI argument list.
            [PT-BR] Lista opcional de argumentos CLI.

    Returns / Retorno:
        int:
            [EN] Process exit code (`0` on success).
            [PT-BR] Código de saída do processo (`0` em sucesso).
    """
    args = parse_args(argv)
    summary = convert_all_datasets(
        split_dir=args.split_dir,
        fewshot_dir=args.fewshot_dir,
        output_dir=args.output_dir,
        force_copy=args.copy_images,
    )
    print(f"Conversão concluída em '{format_portable_path(args.output_dir)}':")
    print(f"  - Arquivos COCO JSON gerados : {len(summary['coco'])}")
    print(f"  - Conjuntos YOLO-seg gerados : {len(summary['yolo_seg'])}")
    print(f"  - Grupos de máscaras PNG     : {len(summary['masks_png'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
