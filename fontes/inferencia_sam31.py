#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[EN] Unified Inference Pipeline with SAM 3.1 and SAM 3 (Group A) for SunPatiens Segmentation.

Scientific Objective:
    Executes controlled, single-GPU evaluation and confidence-threshold calibration for
    foundation models ``facebook/sam3.1`` and ``facebook/sam3`` (Segment Anything Model 3
    with Promptable Concept Segmentation, PCS) on greenhouse/field SunPatiens imagery across
    all four experimental regimes defined in ``fontes/config_experimento.yaml``:
      a) ``zero_shot_texto`` (T): evaluates the 5 standardized English text prompts;
      b) ``few_shot_exemplar`` (I): cross-image visual-exemplar prompting using single-plant
         crops from ``Sumpatiens_FewShot/K_XX`` (K in {1, 3, 5, 10, 20}, seeds 42..46);
      c) ``texto_mais_exemplar`` (T+I): joint text + visual-exemplar conditioning;
      d) ``mascara_vegetacao_v_sam31``: text-prompted total green vegetation mask (V) used
         downstream by semantic weed-exclusion (``mascara_vegetacao_exclusao.py``).

Manuscript Section / Table Mapping:
    - Methodology (Section 2): Foundation model inference, PCS prompt design, strict
      validation-only threshold calibration (``val_calibracao``), identical morphological
      post-processing, and controlled GPU warm-up benchmarking.
    - Results (Group A tables & figures): Zero-shot text prompt sensitivity, few-shot (K x seed)
      scaling curves (T, I, T+I), comparative metrics vs. Groups B/C baselines (trained in
      ``treino_baselines.py``), and latency/VRAM efficiency profiles (``latencia_vram_sam31.csv``).

Experimental Group Context:
    - Group A (this script): ``facebook/sam3.1`` and ``facebook/sam3`` (PCS foundation models).
    - Group B (``treino_baselines.py``): Supervised YOLOv8-seg, YOLO11-seg, Mask R-CNN
      ResNet-50-FPN, and U-Net ResNet-34.
    - Group C (``treino_baselines.py``): Open-vocabulary / hybrid Grounding DINO + SAM,
      YOLOE (``yoloe-11s-seg``), and YOLO11s-seg -> SAM refiner.

Inputs:
    - ``fontes/config_experimento.yaml``: Experiment matrix, prompts, grids, and paths.
    - ``Sumpatiens_70_30/manifest_split_70_30.csv``: Deterministic 70/30 split manifest
      (``treino_efetivo``, ``val_calibracao``, ``teste_30``).
    - ``Sumpatiens_FewShot/manifest_fewshot_seeds.json``: Fixed K-shot seed samplings.
    - ``.env`` (optional): Environment variable ``HF_TOKEN`` for gated Hugging Face Hub repos.

Outputs:
    - ``cache_predicoes/<experimento_id>/<split>/<image_id>_mask.png``: Final binary union mask.
    - ``cache_predicoes/<experimento_id>/<split>/<image_id>_instances.json``: Raw instances
      encoded in row-major ('C') uncompressed RLE with scores and bounding boxes.
    - ``cache_predicoes/<experimento_id>/resumo_execucao.json``: Calibration curve, latency/VRAM
      statistics, runtime library versions, and checkpoint SHA-256 metadata.
    - ``cache_predicoes/indice_experimentos.csv``: Master append/upsert experiment registry.
    - ``cache_predicoes/mascara_vegetacao_sam31/<split>/<image_id>_V_sam31.png``: Total mask V.
    - ``outputs/latencia_vram_sam31.csv``: Filtered Group A latency/VRAM benchmark table.

Environment & Licensing Notices:
    - Hugging Face Token (``.env``): Gated repositories ``facebook/sam3.1`` and ``facebook/sam3``
      require an authenticated token supplied EXCLUSIVELY via the ``HF_TOKEN`` environment
      variable (loaded safely from ``.env``; never hardcode or commit tokens).
    - Meta SAM License: Model weights for SAM 3 / SAM 3.1 are distributed under the Meta SAM
      License. Users must accept the license terms on Hugging Face before downloading weights.

CLI Examples:
    # Run all Group A models and regimes using default config
    python fontes/inferencia_sam31.py --config fontes/config_experimento.yaml

    # Run only SAM 3.1 few-shot exemplar for K=1,5 and seed 42
    python fontes/inferencia_sam31.py --models sam31 --regimes few_shot_exemplar --k-values 1 5 --seeds 42

    # Generate total vegetation mask V with explicit transformers backend
    python fontes/inferencia_sam31.py --models sam31 --regimes mascara_vegetacao_v_sam31 --backend transformers

Metadata:
    - Authors: <PREENCHER AUTORES>
    - Repository DOI: <DEFINIR DOI>
    - Dataverse DOI: <DEFINIR DATAVERSE DOI>
    - License: MIT (Code)

---

[PT-BR] Inferência Unificada com SAM 3.1 e SAM 3 (Grupo A) para Segmentação de SunPatiens.

Objetivo Científico:
    Executa avaliação controlada em GPU única e calibração de limiar de confiança para os
    modelos de fundação ``facebook/sam3.1`` e ``facebook/sam3`` (Segment Anything Model 3
    com Promptable Concept Segmentation, PCS) em imagens de SunPatiens nos quatro regimes
    experimentais definidos em ``fontes/config_experimento.yaml``:
      a) ``zero_shot_texto`` (T): itera pelos 5 prompts padronizados em inglês;
      b) ``few_shot_exemplar`` (I): exemplares visuais cross-image de planta única de
         ``Sumpatiens_FewShot/K_XX`` (K in {1, 3, 5, 10, 20}, seeds 42..46);
      c) ``texto_mais_exemplar`` (T+I): prompt textual combinado aos exemplares visuais;
      d) ``mascara_vegetacao_v_sam31``: geração da máscara total de vegetação verde (V) usada
         na etapa posterior de exclusão semântica de plantas invasoras.

Mapeamento de Seções e Tabelas do Manuscrito:
    - Metodologia (Seção 2): Inferência de modelos de fundação, desenho de prompts PCS,
      calibração estrita em ``val_calibracao``, pós-processamento morfológico idêntico via
      ``mascara_vegetacao_exclusao.py`` e benchmark controlado com warm-up em GPU.
    - Resultados (tabelas e figuras do Grupo A): Sensibilidade aos prompts zero-shot, curvas
      de escalonamento few-shot (K x seed) para T, I e T+I, comparação com baselines dos Grupos
      B/C (``treino_baselines.py``) e perfil de latência/VRAM (``latencia_vram_sam31.csv``).

Contexto dos Grupos Experimentais:
    - Grupo A (este script): ``facebook/sam3.1`` e ``facebook/sam3`` (modelos PCS).
    - Grupo B (``treino_baselines.py``): YOLOv8-seg, YOLO11-seg, Mask R-CNN ResNet-50-FPN
      e U-Net ResNet-34 (supervisionados).
    - Grupo C (``treino_baselines.py``): Grounding DINO + SAM, YOLOE (``yoloe-11s-seg``) e
      híbrido YOLO11s-seg -> refinador SAM (open-vocabulary e híbridos).

Entradas:
    - ``fontes/config_experimento.yaml``: Matriz experimental, prompts, grades e caminhos.
    - ``Sumpatiens_70_30/manifest_split_70_30.csv``: Manifesto determinístico 70/30
      (``treino_efetivo``, ``val_calibracao``, ``teste_30``).
    - ``Sumpatiens_FewShot/manifest_fewshot_seeds.json``: Amostragens fixas K-shot por seed.
    - ``.env`` (opcional): Variável de ambiente ``HF_TOKEN`` para repositórios restritos.

Saídas:
    - ``cache_predicoes/<experimento_id>/<split>/<image_id>_mask.png``: Máscara binária final.
    - ``cache_predicoes/<experimento_id>/<split>/<image_id>_instances.json``: Instâncias brutas
      em RLE descomprimido ordem row-major ('C') com scores e caixas delimitadoras.
    - ``cache_predicoes/<experimento_id>/resumo_execucao.json``: Curva de calibração, métricas
      de latência/VRAM, versões de bibliotecas e hash SHA-256 do checkpoint.
    - ``cache_predicoes/indice_experimentos.csv``: Índice mestre consolidado de experimentos.
    - ``cache_predicoes/mascara_vegetacao_sam31/<split>/<image_id>_V_sam31.png``: Máscara V.
    - ``outputs/latencia_vram_sam31.csv``: Tabela filtrada de latência/VRAM do Grupo A.

Notas de Ambiente e Licenciamento:
    - Token Hugging Face (``.env``): Os repositórios ``facebook/sam3.1`` e ``facebook/sam3``
      exigem token de acesso fornecido EXCLUSIVAMENTE via variável de ambiente ``HF_TOKEN``
      (carregado de ``.env`` sem exposição de segredos).
    - Licença Meta SAM: Os pesos de SAM 3 / SAM 3.1 são distribuídos sob a Meta SAM License.
      É necessário aceitar os termos no Hugging Face antes do download dos pesos.

Exemplos de Uso (CLI):
    # Executar todos os modelos e regimes do Grupo A com a configuração padrão
    python fontes/inferencia_sam31.py --config fontes/config_experimento.yaml

    # Executar apenas SAM 3.1 few-shot por exemplar para K=1,5 e seed 42
    python fontes/inferencia_sam31.py --models sam31 --regimes few_shot_exemplar --k-values 1 5 --seeds 42

    # Gerar máscara total de vegetação V usando backend transformers explícito
    python fontes/inferencia_sam31.py --models sam31 --regimes mascara_vegetacao_v_sam31 --backend transformers

Metadados:
    - Autores: <PREENCHER AUTORES>
    - DOI do Repositório: <DEFINIR DOI>
    - DOI do Dataverse: <DEFINIR DATAVERSE DOI>
    - Licença: MIT (Código)
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib
import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image


# ==============================================================================
# [EN] Project Paths & Global Protocol Constants
# [PT-BR] Caminhos do Projeto e Constantes Globais do Protocolo
# ==============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
FONTES_DIR: Path = Path(__file__).resolve().parent
if str(FONTES_DIR) not in sys.path:
    sys.path.insert(0, str(FONTES_DIR))

import conversao_formatos as cf
import mascara_vegetacao_exclusao as mve
import preparar_splits_e_fewshot as psf


# [EN] Default YAML path holding experimental matrix, prompts, and thresholds | [PT-BR] Caminho YAML padrão com matriz experimental, prompts e limiares
DEFAULT_CONFIG_PATH: Path = FONTES_DIR / "config_experimento.yaml"
# [EN] Minimum confidence kept in raw cache so val calibration sweeps require no re-inference | [PT-BR] Confiança mínima retida no cache bruto para permitir varredura de limiar sem reinferência
RAW_INSTANCE_SCORE_FLOOR: float = 0.12
# [EN] Canonical column schema for cache_predicoes/indice_experimentos.csv | [PT-BR] Esquema canônico de colunas para cache_predicoes/indice_experimentos.csv
INDEX_CSV_COLUMNS: Tuple[str, ...] = (
    "experimento_id",
    "grupo",
    "modelo",
    "variante",
    "repo_id",
    "regime",
    "k",
    "seed",
    "prompt",
    "limiar_calibrado",
    "metrica_calibracao",
    "n_val",
    "n_teste",
    "latencia_media_ms",
    "latencia_dp_ms",
    "latencia_mediana_ms",
    "latencia_p95_ms",
    "fps",
    "vram_pico_mb",
    "tempo_treino_s",
    "resumo_json",
    "timestamp_utc",
)


# ==============================================================================
# [EN] Memory-Compact Candidate Representation (Bit-Packed Crops)
# [PT-BR] Representação Compacta de Candidatos (Recortes Empacotados em Bits)
# ==============================================================================
class Sam3Candidate:
    """
    [EN] Compact instance candidate storing only its bit-packed bounding-box sub-crop.
    Reduces host RAM overhead by ~8-64x when caching many high-resolution masks during
    threshold calibration sweeps across validation and test sets.

    [PT-BR] Instância candidata compacta que armazena apenas o sub-recorte empacotado em bits.
    Reduz o consumo de RAM em ~8-64x ao manter múltiplas máscaras de alta resolução durante
    varreduras de calibração de limiar em validação e teste.
    """

    __slots__ = ("score", "box_xyxy", "label", "_shape", "_crop_bbox", "_packed")

    def __init__(
        self,
        mask: Optional[np.ndarray],
        score: float,
        box_xyxy: Tuple[float, float, float, float],
        label: str = "sunpatiens",
    ) -> None:
        """
        [EN] Initializes a candidate and bit-packs the tight foreground bounding-box crop.
        Args:
            mask: Optional 2D boolean mask (H, W). Pass ``None`` when constructing via ``from_crop``.
            score: Confidence score assigned by the detector/segmenter.
            box_xyxy: Bounding box coordinates ``(x1, y1, x2, y2)`` in pixel space.
            label: Semantic class label (default: ``"sunpatiens"``).
        Returns:
            None.

        [PT-BR] Inicializa um candidato e empacota em bits o recorte justo da máscara binária.
        Parâmetros:
            mask: Máscara booleana 2D opcional (H, W). Passe ``None`` ao construir via ``from_crop``.
            score: Escore de confiança atribuído pelo detector/segmentador.
            box_xyxy: Coordenadas da caixa delimitadora ``(x1, y1, x2, y2)`` em pixels.
            label: Rótulo semântico da classe (padrão: ``"sunpatiens"``).
        Retorno:
            Nenhum.
        """
        self.score = float(score)
        self.box_xyxy = (float(box_xyxy[0]), float(box_xyxy[1]), float(box_xyxy[2]), float(box_xyxy[3]))
        self.label = str(label)
        if mask is None:
            self._shape = (0, 0)
            self._crop_bbox = (0, 0, 0, 0)
            self._packed = np.zeros(0, dtype=np.uint8)
            return
        arr = np.asarray(mask, dtype=bool)
        h, w = arr.shape[:2]
        self._shape = (int(h), int(w))
        rows = np.any(arr, axis=1)
        if not np.any(rows):
            self._crop_bbox = (0, 0, 0, 0)
            self._packed = np.zeros(0, dtype=np.uint8)
            return
        cols = np.any(arr, axis=0)
        ys = np.flatnonzero(rows)
        xs = np.flatnonzero(cols)
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        x0, x1 = int(xs[0]), int(xs[-1]) + 1
        self._crop_bbox = (x0, y0, x1, y1)
        sub = np.ascontiguousarray(arr[y0:y1, x0:x1], dtype=np.uint8)
        self._packed = np.packbits(sub.ravel())

    @classmethod
    def from_crop(
        cls,
        shape: Tuple[int, int],
        crop_bbox: Tuple[int, int, int, int],
        packed: np.ndarray,
        score: float,
        box_xyxy: Tuple[float, float, float, float],
        label: str = "sunpatiens",
    ) -> "Sam3Candidate":
        """
        [EN] Constructs a candidate directly from a pre-packed bit array without reallocating full masks.
        Args:
            shape: Full image dimensions ``(height, width)``.
            crop_bbox: Exclusive tight crop bounds ``(x0, y0, x1, y1)``.
            packed: ``uint8`` 1D bit-packed foreground crop array.
            score: Confidence score.
            box_xyxy: Bounding box ``(x1, y1, x2, y2)`` in pixel space.
            label: Class label string.
        Returns:
            Reconstructed ``Sam3Candidate`` instance.

        [PT-BR] Constrói um candidato diretamente a partir do sub-recorte empacotado em bits.
        Parâmetros:
            shape: Dimensões completas da imagem ``(altura, largura)``.
            crop_bbox: Limites exclusivos do recorte justo ``(x0, y0, x1, y1)``.
            packed: Vetor ``uint8`` 1D empacotado em bits do recorte.
            score: Escore de confiança.
            box_xyxy: Caixa delimitadora ``(x1, y1, x2, y2)`` em pixels.
            label: Rótulo semântico da classe.
        Retorno:
            Instância ``Sam3Candidate`` reconstruída.
        """
        obj = cls(mask=None, score=score, box_xyxy=box_xyxy, label=label)
        obj._shape = (int(shape[0]), int(shape[1]))
        obj._crop_bbox = (
            int(crop_bbox[0]),
            int(crop_bbox[1]),
            int(crop_bbox[2]),
            int(crop_bbox[3]),
        )
        obj._packed = np.asarray(packed, dtype=np.uint8)
        return obj

    def unpack_crop(self) -> np.ndarray:
        """
        [EN] Unpacks only the tight boolean sub-crop ``(y1-y0, x1-x0)`` for fast IoU/union ops.
        Returns:
            2D boolean ``np.ndarray`` of the cropped mask region.

        [PT-BR] Desempacota apenas o sub-recorte booleano ``(y1-y0, x1-x0)`` para IoU/união rápida.
        Retorno:
            Matriz booleana 2D ``np.ndarray`` referente à região recortada.
        """
        x0, y0, x1, y1 = self._crop_bbox
        ch, cw = y1 - y0, x1 - x0
        if ch <= 0 or cw <= 0 or self._packed.size == 0:
            return np.zeros((max(0, ch), max(0, cw)), dtype=bool)
        bits = np.unpackbits(self._packed, count=ch * cw)
        return bits.reshape((ch, cw)).astype(bool, copy=False)

    @property
    def mask(self) -> np.ndarray:
        """
        [EN] Lazily reconstructs the full-resolution boolean mask ``(H, W)`` on demand.
        Returns:
            2D boolean ``np.ndarray`` with full image shape.

        [PT-BR] Reconstrói a máscara booleana em resolução total ``(H, W)`` sob demanda.
        Retorno:
            Matriz booleana 2D ``np.ndarray`` no tamanho completo da imagem.
        """
        h, w = self._shape
        out = np.zeros((h, w), dtype=bool)
        x0, y0, x1, y1 = self._crop_bbox
        if x1 > x0 and y1 > y0 and self._packed.size > 0:
            out[y0:y1, x0:x1] = self.unpack_crop()
        return out

    def crop_to_target(
        self, panel_w: int, target_w: int, target_h: int
    ) -> Optional["Sam3Candidate"]:
        """
        [EN] Crops a detection from a composite exemplar+target canvas strictly to the target image.
        Discards detections whose box center lies in the left exemplar reference panel (``x < panel_w``).
        Args:
            panel_w: Width in pixels of the left exemplar panel.
            target_w: Width of the right target image.
            target_h: Height of the right target image.
        Returns:
            Re-indexed ``Sam3Candidate`` in target coordinates, or ``None`` if outside target.

        [PT-BR] Recorta candidato da tela composta [exemplares | alvo] estritamente para a imagem alvo.
        Descarta detecções cujo centro da caixa está no painel esquerdo de referência (``x < panel_w``).
        Parâmetros:
            panel_w: Largura em pixels do painel esquerdo de exemplares.
            target_w: Largura da imagem alvo à direita.
            target_h: Altura da imagem alvo à direita.
        Retorno:
            ``Sam3Candidate`` reindexado nas coordenadas do alvo, ou ``None`` se fora do alvo.
        """
        x1, y1, x2, y2 = self.box_xyxy
        cx = 0.5 * (x1 + x2)
        if cx < float(panel_w):
            return None
        bx0, by0, bx1, by1 = self._crop_bbox
        ix0 = max(bx0, panel_w)
        ix1 = min(bx1, panel_w + target_w)
        iy0 = max(by0, 0)
        iy1 = min(by1, target_h)
        if ix1 <= ix0 or iy1 <= iy0:
            return None
        crop = self.unpack_crop()[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]
        if not np.any(crop):
            return None
        nx1 = max(0.0, x1 - panel_w)
        nx2 = min(float(target_w), x2 - panel_w)
        ny1 = max(0.0, y1)
        ny2 = min(float(target_h), y2)
        if nx2 <= nx1 + 1.0 or ny2 <= ny1 + 1.0:
            return None
        packed = np.packbits(np.ascontiguousarray(crop, dtype=np.uint8).ravel())
        return Sam3Candidate.from_crop(
            shape=(target_h, target_w),
            crop_bbox=(ix0 - panel_w, iy0, ix1 - panel_w, iy1),
            packed=packed,
            score=self.score,
            box_xyxy=(nx1, ny1, nx2, ny2),
            label=self.label,
        )


# ==============================================================================
# [EN] Path, Environment, Reproducibility & Hashing Utilities
# [PT-BR] Utilitários de Caminhos, Ambiente, Reprodutibilidade e Hashing
# ==============================================================================
def format_portable_path(path: Path, base_dir: Path = PROJECT_ROOT) -> str:
    """
    [EN] Returns a repository-relative POSIX path string for portable JSON/CSV artifacts.
    Args:
        path: Absolute or relative filesystem path.
        base_dir: Reference root directory (default: ``PROJECT_ROOT``).
    Returns:
        POSIX-formatted relative path (or filename fallback if outside ``base_dir``).

    [PT-BR] Retorna caminho POSIX relativo à raiz do repositório para artefatos portáveis.
    Parâmetros:
        path: Caminho absoluto ou relativo do sistema de arquivos.
        base_dir: Diretório raiz de referência (padrão: ``PROJECT_ROOT``).
    Retorno:
        Caminho relativo em formato POSIX (ou nome do arquivo se fora de ``base_dir``).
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
    [EN] Resolves a path relative to ``PROJECT_ROOT`` (keeps already-absolute paths intact).
    Args:
        rel_or_path: Relative or absolute path string / ``Path``.
    Returns:
        Resolved ``Path`` object anchored at ``PROJECT_ROOT`` when relative.

    [PT-BR] Resolve caminho relativo a partir de ``PROJECT_ROOT`` (mantém caminhos absolutos).
    Parâmetros:
        rel_or_path: String ou ``Path`` relativo ou absoluto.
    Retorno:
        Objeto ``Path`` ancorado em ``PROJECT_ROOT`` quando relativo.
    """
    p = Path(rel_or_path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def load_dotenv_safe(env_path: Path = PROJECT_ROOT / ".env") -> None:
    """
    [EN] Loads key-value pairs from ``.env`` into process environment without overwriting
    existing variables or printing secrets (used primarily for ``HF_TOKEN``).
    Args:
        env_path: Path to the ``.env`` file (default: ``PROJECT_ROOT / ".env"``).
    Returns:
        None.

    [PT-BR] Carrega variáveis do arquivo ``.env`` para o ambiente do processo sem sobrescrever
    chaves existentes nem expor segredos (usado principalmente para ``HF_TOKEN``).
    Parâmetros:
        env_path: Caminho do arquivo ``.env`` (padrão: ``PROJECT_ROOT / ".env"``).
    Retorno:
        Nenhum.
    """
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def get_hf_token(config: dict) -> Optional[str]:
    """
    [EN] Retrieves the Hugging Face token exclusively from the configured environment variable.
    Args:
        config: Loaded experiment YAML dictionary.
    Returns:
        Token string if set and non-empty, otherwise ``None``.

    [PT-BR] Obtém o token Hugging Face exclusivamente da variável de ambiente configurada.
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
    Retorno:
        String do token se definida e não vazia; caso contrário ``None``.
    """
    env_var = str(config.get("projeto", {}).get("hf_token_env_var", "HF_TOKEN"))
    token = os.getenv(env_var, "").strip()
    return token if token else None


def load_experiment_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict:
    """
    [EN] Loads and validates ``fontes/config_experimento.yaml``.
    Args:
        config_path: Path to the YAML configuration file.
    Returns:
        Parsed configuration dictionary.

    [PT-BR] Carrega e valida ``fontes/config_experimento.yaml``.
    Parâmetros:
        config_path: Caminho do arquivo YAML de configuração.
    Retorno:
        Dicionário de configuração analisado.
    """
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Arquivo de configuração não encontrado: '{format_portable_path(config_path)}'."
        )
    import yaml  # type: ignore

    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError("config_experimento.yaml inválido.")
    return cfg


def set_global_seed(seed: int) -> None:
    """
    [EN] Fixes Python, NumPy, PyTorch, and cuDNN random seeds for deterministic reproducibility.
    Args:
        seed: Integer random seed (e.g., 42..46 in the experimental protocol).
    Returns:
        None.

    [PT-BR] Fixa sementes aleatórias (Python, NumPy, PyTorch e cuDNN) para reprodutibilidade.
    Parâmetros:
        seed: Semente inteira (ex.: 42..46 no protocolo experimental).
    Retorno:
        Nenhum.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def _package_version(module_name: str) -> Optional[str]:
    """
    [EN] Returns the installed version string of a Python package if importable.
    Args:
        module_name: Importable module name (e.g., ``"transformers"``).
    Returns:
        Version string or ``None`` if unavailable.

    [PT-BR] Retorna a versão instalada de um pacote Python, se disponível.
    Parâmetros:
        module_name: Nome do módulo importável (ex.: ``"transformers"``).
    Retorno:
        String da versão ou ``None`` se indisponível.
    """
    try:
        mod = importlib.import_module(module_name)
        return str(getattr(mod, "__version__", "desconhecida"))
    except Exception:
        return None


def compute_file_sha256_cached(file_path: Path) -> Optional[str]:
    """
    [EN] Computes and caches the SHA-256 integrity hash of a local model checkpoint.
    Uses a ``.sha256`` sidecar keyed by ``file_size:mtime`` so multi-GB checkpoints are
    hashed only once across repeated experiment runs.
    Args:
        file_path: Local checkpoint file path.
    Returns:
        Hexadecimal SHA-256 digest string, or ``None`` if file does not exist.

    [PT-BR] Calcula e faz cache do hash SHA-256 de integridade de um checkpoint local.
    Usa arquivo sidecar ``.sha256`` indexado por ``tamanho:mtime`` para evitar re-hashing
    de checkpoints multi-GB em execuções repetidas.
    Parâmetros:
        file_path: Caminho local do arquivo de checkpoint.
    Retorno:
        String hexadecimal SHA-256 ou ``None`` se o arquivo não existir.
    """
    if not file_path.is_file():
        return None
    sidecar = file_path.with_suffix(file_path.suffix + ".sha256")
    stat = file_path.stat()
    # [EN] Invalidate cached digest if size or modification timestamp changed | [PT-BR] Invalida cache se tamanho ou timestamp mudar
    meta_prefix = f"{stat.st_size}:{int(stat.st_mtime)}:"
    if sidecar.is_file():
        content = sidecar.read_text(encoding="utf-8").strip()
        if content.startswith(meta_prefix):
            return content[len(meta_prefix):]

    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    sha = digest.hexdigest()
    try:
        sidecar.write_text(meta_prefix + sha, encoding="utf-8")
    except OSError:
        pass
    return sha


def collect_runtime_versions(
    checkpoint_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    [EN] Records Python, ML/CV library versions, GPU hardware specs, and checkpoint metadata
    for full scientific auditability inside ``resumo_execucao.json``.
    Args:
        checkpoint_info: Optional dictionary describing model weights and SHA-256 digest.
    Returns:
        Dictionary of software/hardware provenance metadata.

    [PT-BR] Registra versões de Python, bibliotecas, GPU e metadados do checkpoint para
    auditoria científica completa em ``resumo_execucao.json``.
    Parâmetros:
        checkpoint_info: Dicionário opcional com detalhes dos pesos e hash SHA-256.
    Retorno:
        Dicionário com metadados de proveniência de software e hardware.
    """
    info: Dict[str, Any] = {
        "python": platform.python_version(),
        "sistema": platform.platform(),
        "numpy": _package_version("numpy"),
        "opencv": _package_version("cv2"),
        "transformers": _package_version("transformers"),
        "sam3": _package_version("sam3"),
        "ultralytics": _package_version("ultralytics"),
        "torchvision": _package_version("torchvision"),
        "segmentation_models_pytorch": _package_version("segmentation_models_pytorch"),
        "huggingface_hub": _package_version("huggingface_hub"),
        "torch": None,
        "cuda_disponivel": False,
        "cuda_versao": None,
        "gpu_nome": None,
        "gpu_vram_total_mb": None,
        "checkpoint": checkpoint_info or {},
    }
    try:
        import torch

        info["torch"] = str(torch.__version__)
        info["cuda_disponivel"] = bool(torch.cuda.is_available())
        info["cuda_versao"] = str(torch.version.cuda) if torch.version.cuda else None
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_nome"] = str(props.name)
            info["gpu_vram_total_mb"] = round(props.total_memory / (1024.0 * 1024.0), 2)
    except ImportError:
        pass
    return info


# ==============================================================================
# [EN] RLE Encoding & Morphological Post-Processing
# [PT-BR] Codificação RLE e Pós-Processamento Morfológico
# ==============================================================================
def encode_rle_c(mask: np.ndarray) -> Dict[str, Any]:
    """
    [EN] Encodes a 2D boolean mask into uncompressed row-major ('C') Run-Length Encoding.
    Strictly follows the schema contract: ``counts`` always begins with a zero-run count
    ``[n0, n1, n0, ...]`` (if the first pixel is ``True``, ``n0 = 0``).
    Args:
        mask: 2D boolean mask array ``(H, W)``.
    Returns:
        Dictionary ``{"size": [H, W], "counts": [...]}``.

    [PT-BR] Codifica máscara booleana 2D em RLE descomprimido em ordem row-major ('C').
    Segue estritamente o contrato: o vetor ``counts`` sempre inicia com contagem de
    zeros ``[n0, n1, n0, ...]`` (se o primeiro pixel for 1, ``n0 = 0``).
    Parâmetros:
        mask: Matriz booleana 2D ``(H, W)``.
    Retorno:
        Dicionário ``{"size": [H, W], "counts": [...]}``.
    """
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"Máscara 2D esperada para RLE, recebido shape={arr.shape}.")
    h, w = arr.shape
    flat = arr.ravel(order="C")
    if flat.size == 0:
        return {"size": [int(h), int(w)], "counts": []}
    diffs = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], diffs, [flat.size]))
    counts = np.diff(bounds).astype(int).tolist()
    if bool(flat[0]):
        counts.insert(0, 0)
    return {"size": [int(h), int(w)], "counts": counts}


def decode_rle_c(rle: Dict[str, Any]) -> np.ndarray:
    """
    [EN] Decodes a row-major ('C') RLE dictionary starting with zero counts into a 2D bool mask.
    Args:
        rle: Dictionary containing ``"size": [H, W]`` and ``"counts": List[int]``.
    Returns:
        2D boolean ``np.ndarray`` of shape ``(H, W)``.

    [PT-BR] Decodifica RLE em ordem 'C' iniciando com zeros para matriz booleana 2D.
    Parâmetros:
        rle: Dicionário contendo ``"size": [H, W]`` e ``"counts": List[int]``.
    Retorno:
        Matriz booleana 2D ``np.ndarray`` de forma ``(H, W)``.
    """
    h, w = int(rle["size"][0]), int(rle["size"][1])
    counts = rle.get("counts", [])
    flat = np.zeros(h * w, dtype=bool)
    idx = 0
    val = False
    for run in counts:
        c = int(run)
        if val and c > 0:
            flat[idx : idx + c] = True
        idx += c
        val = not val
    return flat.reshape((h, w), order="C")


def get_morphology_params(config: dict) -> mve.ParametrosMorfologia:
    """
    [EN] Extracts uniform ``ParametrosMorfologia`` from ``config_experimento.yaml`` so all
    model groups (A, B, C) share identical morphological post-processing prior to evaluation.
    Args:
        config: Loaded experiment YAML dictionary.
    Returns:
        Populated ``mve.ParametrosMorfologia`` instance.

    [PT-BR] Extrai ``ParametrosMorfologia`` de ``config_experimento.yaml`` de forma uniforme
    para garantir pós-processamento morfológico idêntico em todos os grupos (A, B, C).
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
    Retorno:
        Instância preenchida de ``mve.ParametrosMorfologia``.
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


def union_instances_to_binary_mask(
    instances: Sequence[Sam3Candidate],
    height: int,
    width: int,
    threshold: float,
    morph_params: mve.ParametrosMorfologia,
    apply_morph: bool = True,
) -> np.ndarray:
    """
    [EN] Merges all instance candidates with ``score >= threshold`` into a single binary mask.
    Optionally applies the protocol's shared morphological opening/closing/area filter.
    Args:
        instances: Sequence of ``Sam3Candidate`` objects.
        height: Target image height in pixels.
        width: Target image width in pixels.
        threshold: Minimum confidence score required to include an instance.
        morph_params: Shared morphological filtering parameters.
        apply_morph: Whether to run morphological post-processing (disabled for raw veg mask V).
    Returns:
        2D boolean union mask of shape ``(height, width)``.

    [PT-BR] Une todas as instâncias com ``score >= threshold`` em máscara binária única.
    Opcionalmente aplica o filtro morfológico padronizado (abertura/fechamento/área mínima).
    Parâmetros:
        instances: Sequência de objetos ``Sam3Candidate``.
        height: Altura da imagem alvo em pixels.
        width: Largura da imagem alvo em pixels.
        threshold: Limiar mínimo de confiança para incluir uma instância.
        morph_params: Parâmetros morfológicos compartilhados pelo protocolo.
        apply_morph: Se aplica pós-processamento morfológico (desativado para máscara V bruta).
    Retorno:
        Máscara booleana 2D união de forma ``(height, width)``.
    """
    union_mask = np.zeros((height, width), dtype=bool)
    for inst in instances:
        if float(inst.score) >= float(threshold):
            if hasattr(inst, "_shape") and inst._shape == (height, width):
                x0, y0, x1, y1 = inst._crop_bbox
                if x1 > x0 and y1 > y0 and inst._packed.size > 0:
                    union_mask[y0:y1, x0:x1] |= inst.unpack_crop()
            else:
                m = np.asarray(inst.mask, dtype=bool)
                if m.shape[:2] != (height, width):
                    m = (
                        cv2.resize(
                            m.astype(np.uint8),
                            (width, height),
                            interpolation=cv2.INTER_NEAREST,
                        )
                        > 0
                    )
                union_mask |= m
    if apply_morph and morph_params.aplicar_em_cultura:
        return mve.pos_processar_mascara(union_mask, morph_params)
    return union_mask


# ==============================================================================
# [EN] Dataset Splits, Gold Masks & Few-Shot Asset Loading
# [PT-BR] Splits do Dataset, Máscaras Gold e Carregamento de Ativos Few-Shot
# ==============================================================================
def load_split_records(config: dict) -> Dict[str, List[dict]]:
    """
    [EN] Reads ``manifest_split_70_30.csv`` and groups records by protocol sub-split
    (``treino_efetivo``, ``val_calibracao``, ``teste_30``), preserving Group D categories.
    Args:
        config: Loaded experiment YAML dictionary.
    Returns:
        Dictionary mapping sub-split names to lists of image metadata records.

    [PT-BR] Lê ``manifest_split_70_30.csv`` e organiza registros em ``treino_efetivo``,
    ``val_calibracao`` e ``teste_30`` (preservando categoria do Grupo D).
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
    Retorno:
        Dicionário mapeando cada sub-split para listas de registros de imagem.
    """
    caminhos = config.get("caminhos", {})
    manifest_csv = resolve_project_path(
        caminhos.get("manifest_split_csv", "Sumpatiens_70_30/manifest_split_70_30.csv")
    )
    treino_dir = resolve_project_path(
        caminhos.get("treino_70_dir", "Sumpatiens_70_30/treino_70")
    )
    teste_dir = resolve_project_path(
        caminhos.get("teste_30_dir", "Sumpatiens_70_30/teste_30")
    )
    if not manifest_csv.is_file():
        raise FileNotFoundError(
            f"Manifesto 70/30 não encontrado: '{format_portable_path(manifest_csv)}'."
        )

    splits: Dict[str, List[dict]] = {
        "treino_efetivo": [],
        "val_calibracao": [],
        "teste_30": [],
    }
    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            split_name = row["split"].strip()
            subsplit = row["subsplit_treino"].strip()
            base_dir = treino_dir if split_name == "treino_70" else teste_dir
            jpg_path = base_dir / row["filename_jpg"].strip()
            json_path = base_dir / row["filename_json"].strip()
            if not jpg_path.is_file() or not json_path.is_file():
                raise FileNotFoundError(
                    f"Par imagem/JSON ausente: '{format_portable_path(jpg_path)}'."
                )
            rec = {
                "image_id": row["image_id"].strip(),
                "filename_jpg": row["filename_jpg"].strip(),
                "filename_json": row["filename_json"].strip(),
                "jpg_path": jpg_path,
                "json_path": json_path,
                "categoria": row["categoria"].strip().lower(),
                "split": split_name,
                "subsplit_treino": subsplit,
                "width": int(row["width"]),
                "height": int(row["height"]),
                "num_polygons": int(row["num_polygons"]),
            }
            if subsplit in splits:
                splits[subsplit].append(rec)
            else:
                raise ValueError(f"Subsplit inesperado no manifesto: '{subsplit}'.")
    return splits


def rasterize_gold_crop_mask(json_path: Path, height: int, width: int) -> np.ndarray:
    """
    [EN] Rasterizes ground-truth LabelMe polygons labeled ``'sunpatiens'`` to a bool mask.
    Args:
        json_path: Path to LabelMe JSON annotation file.
        height: Image height in pixels.
        width: Image width in pixels.
    Returns:
        2D boolean ground-truth mask ``(height, width)``.

    [PT-BR] Rasteriza os polígonos gold de ``'sunpatiens'`` para máscara booleana ``(H, W)``.
    Parâmetros:
        json_path: Caminho do arquivo JSON de anotação LabelMe.
        height: Altura da imagem em pixels.
        width: Largura da imagem em pixels.
    Retorno:
        Máscara booleana 2D de referência ``(height, width)``.
    """
    ann = cf.load_labelme_json(json_path)
    polys = cf.extract_polygons(ann, width=width, height=height, target_label="sunpatiens")
    return cf.rasterize_polygons_binary(polys, width=width, height=height) > 0


def _extract_single_bbox_from_json(json_path: Path) -> Tuple[int, int, int, int]:
    """
    [EN] Extracts the integer bounding box ``(xmin, ymin, xmax, ymax)`` of a single-plant polygon.
    Args:
        json_path: Path to single-plant LabelMe JSON annotation.
    Returns:
        Tuple ``(xmin, ymin, xmax, ymax)`` in pixel coordinates.

    [PT-BR] Extrai a bounding box ``(xmin, ymin, xmax, ymax)`` do polígono único de planta.
    Parâmetros:
        json_path: Caminho do JSON LabelMe de planta única.
    Retorno:
        Tupla ``(xmin, ymin, xmax, ymax)`` em coordenadas de pixel.
    """
    ann = cf.load_labelme_json(json_path)
    w = int(ann.get("imageWidth", 0))
    h = int(ann.get("imageHeight", 0))
    polys = cf.extract_polygons(ann, width=max(1, w), height=max(1, h), target_label="sunpatiens")
    if not polys:
        raise ValueError(f"Nenhum polígono 'sunpatiens' em '{format_portable_path(json_path)}'.")
    pts = polys[0]
    return (
        int(math.floor(float(np.min(pts[:, 0])))),
        int(math.floor(float(np.min(pts[:, 1])))),
        int(math.ceil(float(np.max(pts[:, 0])))),
        int(math.ceil(float(np.max(pts[:, 1])))),
    )


def ensure_fewshot_seed_assets(
    config: dict,
    split_records: Dict[str, List[dict]],
    k: int,
    seed: int,
) -> List[dict]:
    """
    [EN] Loads the K single-plant exemplars assigned to ``(k, seed)`` in
    ``manifest_fewshot_seeds.json``. Enforces strict split integrity by asserting every
    support ID belongs to ``treino_efetivo``. Lazily materializes deterministic assets
    under ``Sumpatiens_FewShot/por_semente/seed_XX/K_YY`` when absent (e.g., seeds 43..46).
    Args:
        config: Loaded experiment YAML dictionary.
        split_records: Output dictionary of ``load_split_records``.
        k: Number of support exemplars (K in {1, 3, 5, 10, 20}).
        seed: Sampling seed (42..46).
    Returns:
        List of dicts containing crop/isolated-scene paths and bounding box metadata.

    [PT-BR] Carrega os K exemplares de planta única correspondentes a ``(k, seed)`` segundo
    ``manifest_fewshot_seeds.json``. Garante integridade de split verificando que todo ID
    pertence a ``treino_efetivo``. Caso a seed não tenha sido materializada em
    ``Sumpatiens_FewShot/K_XX`` (ex.: seeds 43..46), gera ativos determinísticos em
    ``Sumpatiens_FewShot/por_semente/seed_XX/K_YY``.
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
        split_records: Saída de ``load_split_records``.
        k: Número de exemplares de suporte (K em {1, 3, 5, 10, 20}).
        seed: Semente de amostragem (42..46).
    Retorno:
        Lista de dicionários com caminhos dos recortes/cenas isoladas e bounding box.
    """
    caminhos = config.get("caminhos", {})
    fewshot_dir = resolve_project_path(caminhos.get("fewshot_dir", "Sumpatiens_FewShot"))
    seeds_json = resolve_project_path(
        caminhos.get("manifest_fewshot_seeds_json", "Sumpatiens_FewShot/manifest_fewshot_seeds.json")
    )
    if not seeds_json.is_file():
        raise FileNotFoundError(
            f"Manifesto few-shot não encontrado: '{format_portable_path(seeds_json)}'."
        )
    with seeds_json.open("r", encoding="utf-8") as handle:
        seeds_data = json.load(handle)

    seed_key = f"seed_{seed}"
    k_key = f"K_{k:02d}"
    amostragens = seeds_data.get("amostragens", {})
    if seed_key not in amostragens or k_key not in amostragens[seed_key]:
        raise KeyError(f"Combinação ({seed_key}, {k_key}) ausente em '{format_portable_path(seeds_json)}'.")

    selected_ids: List[str] = list(amostragens[seed_key][k_key])
    margin_ratio = float(
        config.get("experimento", {})
        .get("split_70_30", {})
        .get("margin_ratio_planta_unica", seeds_data.get("margin_ratio", 0.15))
    )
    pool_by_id = {rec["image_id"]: rec for rec in split_records["treino_efetivo"]}

    default_k_dir = fewshot_dir / k_key
    default_iso_dir = default_k_dir / "cena_isolada"
    seed_k_dir = fewshot_dir / "por_semente" / seed_key / k_key
    seed_iso_dir = seed_k_dir / "cena_isolada"

    assets: List[dict] = []
    for image_id in selected_ids:
        if image_id not in pool_by_id:
            raise RuntimeError(
                f"Violação de split: '{image_id}' em {seed_key}/{k_key} não pertence a treino_efetivo."
            )
        rec = pool_by_id[image_id]
        cand_dirs = [(default_k_dir, default_iso_dir), (seed_k_dir, seed_iso_dir)]
        chosen_paths: Optional[Tuple[Path, Path, Path, Path, Path]] = None
        for k_dir, iso_dir in cand_dirs:
            crop_jpg = k_dir / f"{image_id}_planta_unica.jpg"
            crop_json = k_dir / f"{image_id}_planta_unica.json"
            crop_mask = k_dir / f"{image_id}_planta_unica_mask.png"
            iso_jpg = iso_dir / f"{image_id}_cena_isolada.jpg"
            iso_json = iso_dir / f"{image_id}_cena_isolada.json"
            if all(p.is_file() for p in (crop_jpg, crop_json, crop_mask, iso_jpg, iso_json)):
                chosen_paths = (crop_jpg, crop_json, crop_mask, iso_jpg, iso_json)
                break

        if chosen_paths is None:
            seed_k_dir.mkdir(parents=True, exist_ok=True)
            seed_iso_dir.mkdir(parents=True, exist_ok=True)
            psf.create_single_plant_assets(rec, seed_k_dir, seed_iso_dir, margin_ratio)
            chosen_paths = (
                seed_k_dir / f"{image_id}_planta_unica.jpg",
                seed_k_dir / f"{image_id}_planta_unica.json",
                seed_k_dir / f"{image_id}_planta_unica_mask.png",
                seed_iso_dir / f"{image_id}_cena_isolada.jpg",
                seed_iso_dir / f"{image_id}_cena_isolada.json",
            )

        crop_jpg, crop_json, crop_mask, iso_jpg, iso_json = chosen_paths
        crop_bbox = _extract_single_bbox_from_json(crop_json)
        assets.append(
            {
                "image_id": image_id,
                "categoria": rec["categoria"],
                "orig_jpg": rec["jpg_path"],
                "orig_json": rec["json_path"],
                "planta_unica_jpg": crop_jpg,
                "planta_unica_json": crop_json,
                "planta_unica_mask": crop_mask,
                "cena_isolada_jpg": iso_jpg,
                "cena_isolada_json": iso_json,
                "crop_bbox_xyxy": crop_bbox,
            }
        )
    return assets


# ==============================================================================
# [EN] Validation-Only Confidence Threshold Calibration
# [PT-BR] Calibração de Limiar de Confiança Estritamente em Validação
# ==============================================================================
def _compute_binary_pixel_metrics(pred: np.ndarray, gold: np.ndarray) -> Dict[str, float]:
    """
    [EN] Computes pixel-level binary Precision, Recall, F1 (Dice), and IoU (Jaccard).
    Args:
        pred: Predicted boolean mask.
        gold: Ground-truth boolean mask.
    Returns:
        Dictionary with keys ``"precision"``, ``"recall"``, ``"f1"``, and ``"iou"``.

    [PT-BR] Calcula Precision, Recall, F1 (Dice) e IoU (Jaccard) binários em nível de pixel.
    Parâmetros:
        pred: Máscara booleana predita.
        gold: Máscara booleana de referência (ground truth).
    Retorno:
        Dicionário com chaves ``"precision"``, ``"recall"``, ``"f1"`` e ``"iou"``.
    """
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gold, dtype=bool)
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & (~g)))
    fn = int(np.count_nonzero((~p) & g))
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
    }


def score_calibration_objective(
    metric_name: str,
    precision: float,
    recall: float,
    f1: float,
    iou: float,
) -> float:
    """
    [EN] Evaluates the scalar calibration objective used to pick the optimal threshold on
    ``val_calibracao``.
    Args:
        metric_name: One of ``"f1"``, ``"iou"``, ``"recall"``, or ``"recall_com_piso_precisao"``.
        precision: Mean validation precision.
        recall: Mean validation recall.
        f1: Mean validation F1 score.
        iou: Mean validation IoU score.
    Returns:
        Scalar objective value to maximize.

    [PT-BR] Calcula a função-objetivo escalar para seleção do limiar ótimo em ``val_calibracao``.
    Parâmetros:
        metric_name: Um entre ``"f1"``, ``"iou"``, ``"recall"`` ou ``"recall_com_piso_precisao"``.
        precision: Precisão média em validação.
        recall: Revocação média em validação.
        f1: F1 médio em validação.
        iou: IoU médio em validação.
    Retorno:
        Valor escalar da função-objetivo a maximizar.
    """
    if metric_name == "recall_com_piso_precisao":
        return recall if precision >= 0.50 else (0.5 * f1)
    if metric_name == "iou":
        return iou
    if metric_name == "recall":
        return recall
    return f1


def calibrate_threshold_on_val(
    val_predictions: Dict[str, List[Sam3Candidate]],
    val_records: Sequence[dict],
    threshold_grid: Sequence[float],
    metric_name: str,
    morph_params: mve.ParametrosMorfologia,
    default_threshold: float,
) -> Tuple[float, List[Dict[str, float]]]:
    """
    [EN] Calibrates the confidence threshold STRICTLY on ``val_calibracao`` to prevent
    test-set leakage. Never reads ``teste_30``. Breaks ties in favor of higher Recall
    (minimizing missed crop foliage).
    Args:
        val_predictions: Mapping ``image_id -> List[Sam3Candidate]`` for validation images.
        val_records: Validation split image metadata records.
        threshold_grid: Candidate thresholds to evaluate.
        metric_name: Scalar calibration criterion.
        morph_params: Shared morphological filtering parameters.
        default_threshold: Fallback threshold when grid or records are empty.
    Returns:
        Tuple ``(best_threshold, history_rows)``.

    [PT-BR] Calibra o limiar de confiança ESTRITAMENTE sobre ``val_calibracao`` para evitar
    vazamento do conjunto de teste. Nunca acessa imagens de ``teste_30``. Em empates,
    prioriza maior Recall (minimizando omissão de folhagem da cultura).
    Parâmetros:
        val_predictions: Mapeamento ``image_id -> List[Sam3Candidate]`` para validação.
        val_records: Registros de metadados do split de validação.
        threshold_grid: Grade de limiares candidatos a avaliar.
        metric_name: Critério escalar de calibração.
        morph_params: Parâmetros morfológicos compartilhados.
        default_threshold: Limiar fallback caso grade ou registros estejam vazios.
    Retorno:
        Tupla ``(best_threshold, history_rows)``.
    """
    if not val_records or not threshold_grid:
        return float(default_threshold), []

    gold_masks: Dict[str, np.ndarray] = {}
    for rec in val_records:
        gold_masks[rec["image_id"]] = rasterize_gold_crop_mask(
            rec["json_path"], rec["height"], rec["width"]
        )

    history: List[Dict[str, float]] = []
    best_thresh = float(default_threshold)
    best_score = -1.0
    best_recall = -1.0

    for thr in sorted(set(float(t) for t in threshold_grid)):
        precs: List[float] = []
        recs: List[float] = []
        f1s: List[float] = []
        ious: List[float] = []
        for rec in val_records:
            img_id = rec["image_id"]
            cands = val_predictions.get(img_id, [])
            pred_mask = union_instances_to_binary_mask(
                cands,
                height=rec["height"],
                width=rec["width"],
                threshold=thr,
                morph_params=morph_params,
                apply_morph=True,
            )
            m = _compute_binary_pixel_metrics(pred_mask, gold_masks[img_id])
            precs.append(m["precision"])
            recs.append(m["recall"])
            f1s.append(m["f1"])
            ious.append(m["iou"])

        mean_p = float(np.mean(precs))
        mean_r = float(np.mean(recs))
        mean_f1 = float(np.mean(f1s))
        mean_iou = float(np.mean(ious))
        target_val = score_calibration_objective(
            metric_name=metric_name,
            precision=mean_p,
            recall=mean_r,
            f1=mean_f1,
            iou=mean_iou,
        )

        history.append(
            {
                "limiar": float(thr),
                "precision": round(mean_p, 6),
                "recall": round(mean_r, 6),
                "f1": round(mean_f1, 6),
                "iou": round(mean_iou, 6),
                "criterio": round(target_val, 6),
            }
        )
        if (target_val > best_score + 1e-9) or (
            abs(target_val - best_score) <= 1e-9 and mean_r > best_recall + 1e-9
        ):
            best_score = target_val
            best_recall = mean_r
            best_thresh = float(thr)

    return best_thresh, history


# ==============================================================================
# [EN] GPU/CUDA Synchronization, Warm-Up & VRAM Benchmarking
# [PT-BR] Sincronização GPU/CUDA, Aquecimento (Warm-Up) e Benchmark de VRAM
# ==============================================================================
def _sync_cuda_if_available(use_cuda: bool) -> None:
    """
    [EN] Calls ``torch.cuda.synchronize()`` to ensure accurate wall-clock timing across
    asynchronous CUDA kernels.
    Args:
        use_cuda: Flag indicating whether CUDA synchronization is requested.
    Returns:
        None.

    [PT-BR] Executa ``torch.cuda.synchronize()`` para garantir medição precisa de tempo real
    em kernels CUDA assíncronos.
    Parâmetros:
        use_cuda: Indica se a sincronização CUDA está habilitada.
    Retorno:
        Nenhum.
    """
    if not use_cuda:
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_inference_with_warmup(
    infer_fn: Callable[[Path], List[Sam3Candidate]],
    warmup_paths: Sequence[Path],
    eval_records: Sequence[dict],
    warmup_runs: int = 10,
    use_cuda: bool = True,
) -> Tuple[Dict[str, List[Sam3Candidate]], Dict[str, Any]]:
    """
    [EN] Measures per-image inference latency (ms), FPS, and peak GPU VRAM (MB) after
    ``warmup_runs`` discarded passes, using ``torch.cuda.synchronize()`` around each call
    and ``torch.cuda.max_memory_allocated()`` for peak memory reporting.
    Args:
        infer_fn: Callable mapping an image ``Path`` to ``List[Sam3Candidate]``.
        warmup_paths: Image paths used solely for GPU kernel/allocator warm-up.
        eval_records: Evaluation split records (typically ``teste_30``).
        warmup_runs: Number of warm-up passes prior to resetting peak VRAM counters.
        use_cuda: Enable CUDA synchronization and memory telemetry.
    Returns:
        Tuple ``(predictions_by_image_id, benchmark_summary_dict)``.

    [PT-BR] Mede latência por imagem (ms), FPS e pico de VRAM (MB) após ``warmup_runs``
    execuções descartadas, usando ``torch.cuda.synchronize()`` em cada chamada e
    ``torch.cuda.max_memory_allocated()`` para o pico de memória.
    Parâmetros:
        infer_fn: Função que recebe ``Path`` da imagem e retorna ``List[Sam3Candidate]``.
        warmup_paths: Caminhos usados apenas para aquecimento de kernels/alocador GPU.
        eval_records: Registros do split avaliado (tipicamente ``teste_30``).
        warmup_runs: Número de passagens de warm-up antes de zerar os contadores de VRAM.
        use_cuda: Habilita sincronização CUDA e telemetria de memória.
    Retorno:
        Tupla ``(predictions_by_image_id, benchmark_summary_dict)``.
    """
    # [EN] Warm up GPU kernels and CUDA caching allocator | [PT-BR] Aquece kernels GPU e alocador CUDA
    if warmup_paths and warmup_runs > 0:
        for i in range(warmup_runs):
            _ = infer_fn(warmup_paths[i % len(warmup_paths)])
        _sync_cuda_if_available(use_cuda)

    cuda_active = False
    if use_cuda:
        try:
            import torch

            if torch.cuda.is_available():
                cuda_active = True
                # [EN] Reset peak VRAM watermark right before timed evaluation | [PT-BR] Zera pico de VRAM antes da avaliação cronometrada
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            cuda_active = False

    latencies_ms: List[float] = []
    predictions: Dict[str, List[Sam3Candidate]] = {}

    for rec in eval_records:
        _sync_cuda_if_available(cuda_active)
        t0 = time.perf_counter()
        cands = infer_fn(rec["jpg_path"])
        _sync_cuda_if_available(cuda_active)
        t1 = time.perf_counter()
        wall_ms = (t1 - t0) * 1000.0
        # [EN] Respect GPU-only latency override when raw disk cache bypasses forward pass | [PT-BR] Usa latência GPU real salva no cache quando o forward é pulado
        extra_ms = float(getattr(infer_fn, "_last_latency_override_ms", 0.0) or 0.0)
        latencies_ms.append(max(wall_ms, extra_ms))
        predictions[rec["image_id"]] = cands

    vram_peak_mb = 0.0
    vram_reserved_mb = 0.0
    if cuda_active:
        import torch

        vram_peak_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        vram_reserved_mb = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0))

    arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(1)
    mean_ms = float(np.mean(arr))
    benchmark = {
        "warmup_execucoes": int(warmup_runs),
        "n_imagens_medidas": int(len(eval_records)),
        "latencia_media_ms": round(mean_ms, 3),
        "latencia_dp_ms": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3),
        "latencia_mediana_ms": round(float(np.median(arr)), 3),
        "latencia_p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / mean_ms, 3) if mean_ms > 0 else 0.0,
        "vram_pico_mb": round(vram_peak_mb, 2),
        "vram_reservada_mb": round(vram_reserved_mb, 2),
        "cuda_sincronizado": bool(cuda_active),
    }
    return predictions, benchmark


# ==============================================================================
# [EN] Prediction Cache Schema & Global Experiment Index Persistence
# [PT-BR] Esquema de Cache de Predições e Persistência do Índice Global
# ==============================================================================
def save_image_prediction_cache(
    exp_dir: Path,
    split_name: str,
    rec: dict,
    candidates: Sequence[Sam3Candidate],
    threshold: float,
    morph_params: mve.ParametrosMorfologia,
    apply_morph: bool = True,
    prob_map: Optional[np.ndarray] = None,
    score_floor: float = RAW_INSTANCE_SCORE_FLOOR,
) -> Path:
    """
    [EN] Writes a single image's standardized cache artifacts under ``cache_predicoes/``:
      - ``<image_id>_mask.png``: binary union mask (0/255) at ``threshold``;
      - ``<image_id>_instances.json``: top-60 instances (``score >= score_floor``) in RLE 'C';
      - ``<image_id>_prob.png``: optional continuous probability map (e.g., U-Net).
    Args:
        exp_dir: Experiment cache directory ``cache_predicoes/<exp_id>``.
        split_name: Sub-split folder name (``val_calibracao`` or ``teste_30``).
        rec: Image metadata record.
        candidates: Raw ``Sam3Candidate`` list for the image.
        threshold: Calibrated confidence threshold applied to form ``_mask.png``.
        morph_params: Shared morphological filtering parameters.
        apply_morph: Whether to apply morphological post-processing.
        prob_map: Optional 2D float probability map in ``[0, 1]``.
        score_floor: Minimum confidence saved in ``_instances.json``.
    Returns:
        Path to the saved ``<image_id>_mask.png``.

    [PT-BR] Salva os artefatos padronizados de predição no cache unificado ``cache_predicoes/``:
      - ``<image_id>_mask.png``: máscara binária união (0/255) no ``limiar_calibrado``;
      - ``<image_id>_instances.json``: até 60 instâncias (``score >= score_floor``) em RLE 'C';
      - ``<image_id>_prob.png``: opcional para U-Net / mapas de probabilidade.
    Parâmetros:
        exp_dir: Diretório do experimento em ``cache_predicoes/<exp_id>``.
        split_name: Nome do sub-split (``val_calibracao`` ou ``teste_30``).
        rec: Registro de metadados da imagem.
        candidates: Lista bruta de ``Sam3Candidate`` da imagem.
        threshold: Limiar de confiança calibrado usado para gerar ``_mask.png``.
        morph_params: Parâmetros morfológicos compartilhados.
        apply_morph: Se aplica pós-processamento morfológico.
        prob_map: Mapa de probabilidade 2D float opcional em ``[0, 1]``.
        score_floor: Confiança mínima gravada em ``_instances.json``.
    Retorno:
        Caminho do arquivo ``<image_id>_mask.png`` salvo.
    """
    split_dir = exp_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    img_id = rec["image_id"]
    h, w = int(rec["height"]), int(rec["width"])

    binary_mask = union_instances_to_binary_mask(
        candidates,
        height=h,
        width=w,
        threshold=threshold,
        morph_params=morph_params,
        apply_morph=apply_morph,
    )
    mask_path = split_dir / f"{img_id}_mask.png"
    cv2.imwrite(str(mask_path), np.where(binary_mask, 255, 0).astype(np.uint8))

    prob_rel: Optional[str] = None
    if prob_map is not None:
        pm = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
        if pm.shape[:2] != (h, w):
            pm = cv2.resize(pm, (w, h), interpolation=cv2.INTER_LINEAR)
        prob_path = split_dir / f"{img_id}_prob.png"
        cv2.imwrite(str(prob_path), np.round(pm * 255.0).astype(np.uint8))
        prob_rel = format_portable_path(prob_path)

    kept = [c for c in candidates if float(c.score) >= float(score_floor)]
    kept.sort(key=lambda c: float(c.score), reverse=True)
    kept = kept[:60]

    inst_payload = []
    for c in kept:
        if hasattr(c, "_shape") and c._shape != (h, w):
            m = np.asarray(c.mask, dtype=bool)
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            rle = encode_rle_c(m)
        else:
            rle = encode_rle_c(np.asarray(c.mask, dtype=bool))
        inst_payload.append(
            {
                "score": round(float(c.score), 6),
                "bbox_xyxy": [round(float(v), 2) for v in c.box_xyxy],
                "label": str(c.label),
                "rle": rle,
            }
        )

    json_payload = {
        "image_id": img_id,
        "categoria": rec.get("categoria", ""),
        "height": h,
        "width": w,
        "limiar_calibrado": float(threshold),
        "score_floor": float(score_floor),
        "rle_order": "C",
        "num_instancias_filtradas": sum(1 for c in kept if float(c.score) >= float(threshold)),
        "num_instancias_brutas": len(inst_payload),
        "mask_file": format_portable_path(mask_path),
        "prob_map_file": prob_rel,
        "instancias": inst_payload,
    }
    json_path = split_dir / f"{img_id}_instances.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(json_payload, handle, ensure_ascii=False)
    return mask_path


def upsert_experiment_index(cache_root: Path, row: Dict[str, Any]) -> Path:
    """
    [EN] Inserts or updates an experiment row inside ``cache_predicoes/indice_experimentos.csv``.
    Rows are deterministically sorted by ``experimento_id``.
    Args:
        cache_root: Root directory of ``cache_predicoes``.
        row: Dictionary matching ``INDEX_CSV_COLUMNS``.
    Returns:
        Path to the updated CSV index file.

    [PT-BR] Atualiza ou insere registro em ``cache_predicoes/indice_experimentos.csv``.
    Linhas são ordenadas deterministicamente por ``experimento_id``.
    Parâmetros:
        cache_root: Diretório raiz de ``cache_predicoes``.
        row: Dicionário compatível com ``INDEX_CSV_COLUMNS``.
    Retorno:
        Caminho do arquivo CSV de índice atualizado.
    """
    cache_root.mkdir(parents=True, exist_ok=True)
    index_csv = cache_root / "indice_experimentos.csv"
    existing: Dict[str, Dict[str, Any]] = {}
    if index_csv.is_file():
        with index_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            for item in csv.DictReader(handle):
                exp_id = str(item.get("experimento_id", "")).strip()
                if exp_id:
                    existing[exp_id] = item

    existing[str(row["experimento_id"])] = {col: row.get(col, "") for col in INDEX_CSV_COLUMNS}
    ordered_rows = [existing[k] for k in sorted(existing.keys())]

    with index_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(INDEX_CSV_COLUMNS))
        writer.writeheader()
        for r in ordered_rows:
            writer.writerow(r)
    return index_csv


def save_experiment_outputs(
    cache_root: Path,
    exp_dir: Path,
    metadata: Dict[str, Any],
    benchmark: Dict[str, Any],
    versions: Dict[str, Any],
    calibration_history: List[Dict[str, float]],
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    [EN] Writes ``resumo_execucao.json`` with full experiment provenance and updates the
    global ``indice_experimentos.csv`` registry.
    Args:
        cache_root: Root directory of ``cache_predicoes``.
        exp_dir: Experiment output directory.
        metadata: Core experiment identifiers, hyperparameters, and split counts.
        benchmark: Latency/FPS/VRAM summary dictionary.
        versions: Runtime software/hardware/checkpoint provenance dictionary.
        calibration_history: Threshold sweep metrics recorded on ``val_calibracao``.
        extra: Optional extra metadata (e.g., support exemplar image IDs).
    Returns:
        Path to ``resumo_execucao.json``.

    [PT-BR] Salva ``resumo_execucao.json`` com proveniência completa e atualiza o índice
    global ``indice_experimentos.csv``.
    Parâmetros:
        cache_root: Diretório raiz de ``cache_predicoes``.
        exp_dir: Diretório de saída do experimento.
        metadata: Identificadores, hiperparâmetros e contagens de split.
        benchmark: Dicionário resumo de latência/FPS/VRAM.
        versions: Dicionário de proveniência de software/hardware/checkpoint.
        calibration_history: Histórico da varredura de limiar em ``val_calibracao``.
        extra: Metadados extras opcionais (ex.: IDs das imagens de suporte).
    Retorno:
        Caminho de ``resumo_execucao.json``.
    """
    exp_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    resumo_path = exp_dir / "resumo_execucao.json"
    payload = {
        **metadata,
        "benchmark": benchmark,
        "latencia_media_ms": benchmark["latencia_media_ms"],
        "latencia_dp_ms": benchmark["latencia_dp_ms"],
        "vram_pico_mb": benchmark["vram_pico_mb"],
        "versoes": versions,
        "calibracao_val_historico": calibration_history,
        "extra": extra or {},
        "timestamp_utc": ts,
    }
    with resumo_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    index_row = {
        "experimento_id": metadata["experimento_id"],
        "grupo": metadata["grupo"],
        "modelo": metadata["modelo"],
        "variante": metadata.get("variante", ""),
        "repo_id": metadata.get("repo_id", ""),
        "regime": metadata["regime"],
        "k": "" if metadata.get("k") is None else metadata["k"],
        "seed": metadata["seed"],
        "prompt": metadata.get("prompt") or "",
        "limiar_calibrado": metadata["limiar_calibrado"],
        "metrica_calibracao": metadata.get("metrica_calibracao", "f1"),
        "n_val": metadata.get("n_val", 0),
        "n_teste": metadata.get("n_teste", 0),
        "latencia_media_ms": benchmark["latencia_media_ms"],
        "latencia_dp_ms": benchmark["latencia_dp_ms"],
        "latencia_mediana_ms": benchmark["latencia_mediana_ms"],
        "latencia_p95_ms": benchmark["latencia_p95_ms"],
        "fps": benchmark["fps"],
        "vram_pico_mb": benchmark["vram_pico_mb"],
        "tempo_treino_s": metadata.get("tempo_treino_s", 0.0),
        "resumo_json": format_portable_path(resumo_path),
        "timestamp_utc": ts,
    }
    upsert_experiment_index(cache_root, index_row)
    return resumo_path


# ==============================================================================
# [EN] Mask IoU, Non-Maximum Suppression & Visual-Exemplar Composite Canvas
# [PT-BR] IoU de Máscara, NMS e Tela Composta de Exemplares Visuais
# ==============================================================================
def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    """
    [EN] Computes Intersection-over-Union (IoU) between two full boolean masks.
    Args:
        m1: First 2D boolean mask.
        m2: Second 2D boolean mask.
    Returns:
        IoU value in ``[0.0, 1.0]``.

    [PT-BR] Calcula IoU entre duas máscaras booleanas completas.
    Parâmetros:
        m1: Primeira máscara booleana 2D.
        m2: Segunda máscara booleana 2D.
    Retorno:
        Valor de IoU em ``[0.0, 1.0]``.
    """
    inter = int(np.count_nonzero(m1 & m2))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(m1 | m2))
    return inter / float(union) if union > 0 else 0.0


def _candidate_iou(c1: Sam3Candidate, c2: Sam3Candidate) -> float:
    """
    [EN] Computes fast IoU between two ``Sam3Candidate`` instances using bounding-box
    intersection and bit-packed sub-crops (avoids allocating full-resolution masks).
    Args:
        c1: First candidate.
        c2: Second candidate.
    Returns:
        IoU value in ``[0.0, 1.0]``.

    [PT-BR] Calcula IoU rápido entre dois ``Sam3Candidate`` via interseção de caixas e
    sub-recortes empacotados (evita alocar máscaras em resolução cheia).
    Parâmetros:
        c1: Primeiro candidato.
        c2: Segundo candidato.
    Retorno:
        Valor de IoU em ``[0.0, 1.0]``.
    """
    if getattr(c1, "_shape", None) != getattr(c2, "_shape", None) or not hasattr(c1, "_crop_bbox"):
        return _mask_iou(c1.mask, c2.mask)
    x0a, y0a, x1a, y1a = c1._crop_bbox
    x0b, y0b, x1b, y1b = c2._crop_bbox
    ix0 = max(x0a, x0b)
    iy0 = max(y0a, y0b)
    ix1 = min(x1a, x1b)
    iy1 = min(y1a, y1b)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    ca = c1.unpack_crop()
    cb = c2.unpack_crop()
    sub_a = ca[iy0 - y0a : iy1 - y0a, ix0 - x0a : ix1 - x0a]
    sub_b = cb[iy0 - y0b : iy1 - y0b, ix0 - x0b : ix1 - x0b]
    inter = int(np.count_nonzero(sub_a & sub_b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(ca)) + int(np.count_nonzero(cb)) - inter
    return inter / float(union) if union > 0 else 0.0


def apply_mask_nms(
    candidates: Sequence[Sam3Candidate],
    iou_threshold: float = 0.65,
    max_instances: int = 100,
) -> List[Sam3Candidate]:
    """
    [EN] Applies greedy Non-Maximum Suppression (NMS) based on mask IoU, ordered by score.
    Args:
        candidates: Input candidate instances.
        iou_threshold: Overlap threshold above which lower-scoring duplicates are dropped.
        max_instances: Maximum number of instances retained.
    Returns:
        Filtered list of ``Sam3Candidate`` objects.

    [PT-BR] Aplica Supressão Não-Máxima (NMS) gulosa baseada em IoU de máscara por score.
    Parâmetros:
        candidates: Instâncias candidatas de entrada.
        iou_threshold: Limiar de sobreposição para descartar duplicatas de menor score.
        max_instances: Número máximo de instâncias mantidas.
    Retorno:
        Lista filtrada de objetos ``Sam3Candidate``.
    """
    ordered = sorted(candidates, key=lambda c: float(c.score), reverse=True)
    kept: List[Sam3Candidate] = []
    for cand in ordered:
        if len(kept) >= max_instances:
            break
        if any(_candidate_iou(cand, prev) >= iou_threshold for prev in kept):
            continue
        kept.append(cand)
    return kept


def build_exemplar_composite_canvas(
    target_image_rgb: np.ndarray,
    positive_crops: Sequence[Tuple[np.ndarray, Tuple[int, int, int, int]]],
) -> Tuple[np.ndarray, int, List[Tuple[float, float, float, float, bool]]]:
    """
    [EN] Builds a side-by-side composite canvas ``[exemplar panel | target image]`` enabling
    cross-image visual-exemplar transfer in SAM 3 / SAM 3.1 single-pass PCS grounding.
    Positive bounding-box prompts are placed only in the left panel; predictions are later
    cropped strictly to the right target region (``x >= panel_w``).
    Args:
        target_image_rgb: Target RGB image ``(H, W, 3)``.
        positive_crops: Sequence of ``(crop_rgb, bbox_xyxy)`` single-plant exemplars.
    Returns:
        Tuple ``(composite_rgb, panel_w, boxes_xyxy_labels)`` where each box tuple is
        ``(x1, y1, x2, y2, is_positive)``.

    [PT-BR] Constrói tela composta ``[painel de exemplares à esquerda | imagem alvo à direita]``
    para transferência cross-image de exemplares visuais no SAM 3 / SAM 3.1.
    As caixas positivas são posicionadas apenas no painel esquerdo; as predições são depois
    recortadas estritamente para a região alvo à direita (``x >= panel_w``).
    Parâmetros:
        target_image_rgb: Imagem alvo RGB ``(H, W, 3)``.
        positive_crops: Sequência de exemplares ``(crop_rgb, bbox_xyxy)`` de planta única.
    Retorno:
        Tupla ``(composite_rgb, panel_w, boxes_xyxy_labels)`` onde cada caixa é
        ``(x1, y1, x2, y2, is_positive)``.
    """
    th, tw = target_image_rgb.shape[:2]
    total_tiles = len(positive_crops)
    if total_tiles == 0:
        return target_image_rgb, 0, []

    # [EN] Adaptive grid layout to preserve exemplar aspect ratio and detail | [PT-BR] Grade adaptativa para preservar aspecto e detalhe dos exemplares
    cols = 1 if total_tiles <= 3 else (2 if total_tiles <= 10 else 3)
    rows = int(math.ceil(total_tiles / float(cols)))
    tile_size = max(128, min(384, th // max(1, rows)))
    panel_w = cols * tile_size

    # [EN] Neutral gray padding (114) matches standard detection letterbox background | [PT-BR] Preenchimento cinza neutro (114) padrão de letterbox
    canvas = np.full((th, panel_w + tw, 3), 114, dtype=np.uint8)
    canvas[:, panel_w : panel_w + tw] = target_image_rgb

    boxes_labels: List[Tuple[float, float, float, float, bool]] = []
    items: List[Tuple[np.ndarray, Optional[Tuple[int, int, int, int]], bool]] = [
        (crop_rgb, bbox, True) for crop_rgb, bbox in positive_crops
    ]

    for idx, (tile_img, orig_box, is_pos) in enumerate(items):
        r = idx // cols
        c = idx % cols
        if r * tile_size >= th:
            break
        ih, iw = tile_img.shape[:2]
        avail_h = min(tile_size, th - r * tile_size)
        scale = min((tile_size - 4) / float(max(1, iw)), (avail_h - 4) / float(max(1, ih)))
        nw = max(4, int(round(iw * scale)))
        nh = max(4, int(round(ih * scale)))
        resized = cv2.resize(tile_img, (nw, nh), interpolation=cv2.INTER_AREA)

        ox = c * tile_size + (tile_size - nw) // 2
        oy = r * tile_size + (avail_h - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized

        if orig_box is not None:
            bx1, by1, bx2, by2 = orig_box
            cx1 = ox + max(0.0, float(bx1)) * scale
            cy1 = oy + max(0.0, float(by1)) * scale
            cx2 = ox + min(float(iw), float(bx2)) * scale
            cy2 = oy + min(float(ih), float(by2)) * scale
            if cx2 > cx1 + 2 and cy2 > cy1 + 2:
                boxes_labels.append((cx1, cy1, cx2, cy2, is_pos))

    return canvas, panel_w, boxes_labels


def _crop_candidates_from_composite(
    candidates: Sequence[Sam3Candidate],
    panel_w: int,
    target_w: int,
    target_h: int,
) -> List[Sam3Candidate]:
    """
    [EN] Maps detections from the composite canvas back to target-image coordinates,
    discarding candidates belonging to the left exemplar reference panel.
    Args:
        candidates: Raw detections on the composite canvas.
        panel_w: Width of the left exemplar panel.
        target_w: Target image width.
        target_h: Target image height.
    Returns:
        List of ``Sam3Candidate`` objects aligned to the target image.

    [PT-BR] Recorta detecções da tela composta estritamente para a região da imagem alvo,
    descartando candidatos pertencentes ao painel esquerdo de exemplares.
    Parâmetros:
        candidates: Detecções brutas na tela composta.
        panel_w: Largura do painel esquerdo de exemplares.
        target_w: Largura da imagem alvo.
        target_h: Altura da imagem alvo.
    Retorno:
        Lista de ``Sam3Candidate`` alinhados à imagem alvo.
    """
    if panel_w <= 0:
        return list(candidates)
    out: List[Sam3Candidate] = []
    for cand in candidates:
        cropped = cand.crop_to_target(panel_w, target_w, target_h)
        if cropped is not None:
            out.append(cropped)
    return out


# ==============================================================================
# [EN] SAM 3 / SAM 3.1 Backend Abstraction & Implementations
# [PT-BR] Abstração de Backends e Implementações SAM 3 / SAM 3.1
# ==============================================================================
class BaseSam3Backend:
    """
    [EN] Abstract backend interface unifying native ``facebookresearch/sam3`` and
    Hugging Face ``transformers`` implementations of SAM 3 / SAM 3.1.

    [PT-BR] Interface abstrata que unifica os backends nativo ``facebookresearch/sam3`` e
    Hugging Face ``transformers`` para SAM 3 / SAM 3.1.
    """

    def __init__(self, repo_id: str, config: dict) -> None:
        """
        [EN] Initializes shared backend attributes.
        Args:
            repo_id: Hugging Face repository ID (e.g., ``"facebook/sam3.1"``).
            config: Loaded experiment YAML dictionary.
        Returns:
            None.

        [PT-BR] Inicializa atributos compartilhados do backend.
        Parâmetros:
            repo_id: ID do repositório no Hugging Face (ex.: ``"facebook/sam3.1"``).
            config: Dicionário YAML carregado do experimento.
        Retorno:
            Nenhum.
        """
        self.repo_id = repo_id
        self.config = config
        self.checkpoint_info: Dict[str, Any] = {"repo_id": repo_id}

    def _run_single_canvas(
        self,
        canvas_rgb: np.ndarray,
        text_prompt: Optional[str],
        boxes_labels: Sequence[Tuple[float, float, float, float, bool]],
    ) -> List[Sam3Candidate]:
        """
        [EN] Runs forward inference on a single image canvas (target or composite).
        Args:
            canvas_rgb: Input RGB canvas ``(H, W, 3)``.
            text_prompt: Optional English concept text prompt.
            boxes_labels: Optional list of ``(x1, y1, x2, y2, is_positive)`` box prompts.
        Returns:
            List of raw ``Sam3Candidate`` detections.

        [PT-BR] Executa inferência em uma única tela (alvo ou composta com exemplares).
        Parâmetros:
            canvas_rgb: Tela de entrada RGB ``(H, W, 3)``.
            text_prompt: Prompt textual conceitual opcional em inglês.
            boxes_labels: Lista opcional de caixas ``(x1, y1, x2, y2, is_positive)``.
        Retorno:
            Lista de detecções brutas ``Sam3Candidate``.
        """
        raise NotImplementedError

    def predict(
        self,
        image_rgb: np.ndarray,
        text_prompt: Optional[str] = None,
        positive_crops: Sequence[Tuple[np.ndarray, Tuple[int, int, int, int]]] = (),
        max_exemplars_per_pass: int = 8,
    ) -> List[Sam3Candidate]:
        """
        [EN] Runs unified prediction for text-only (T), visual-exemplar (I), or joint (T+I)
        prompting. Batches exemplars into composite canvases of size ``max_exemplars_per_pass``
        and reconciles cross-batch detections with mask NMS.
        Args:
            image_rgb: Target RGB image ``(H, W, 3)``.
            text_prompt: Optional text concept prompt.
            positive_crops: Optional single-plant exemplar crops ``(rgb, bbox_xyxy)``.
            max_exemplars_per_pass: Maximum exemplars packed into each composite canvas.
        Returns:
            NMS-filtered list of ``Sam3Candidate`` instances in target coordinates.

        [PT-BR] Executa inferência unificada para texto (T), exemplar visual (I) ou ambos (T+I).
        Agrupa exemplares em lotes de até ``max_exemplars_per_pass`` por tela composta e
        reconcilia detecções entre lotes usando NMS de máscara.
        Parâmetros:
            image_rgb: Imagem alvo RGB ``(H, W, 3)``.
            text_prompt: Prompt textual conceitual opcional.
            positive_crops: Exemplares opcionais de planta única ``(rgb, bbox_xyxy)``.
            max_exemplars_per_pass: Máximo de exemplares por tela composta.
        Retorno:
            Lista filtrada por NMS de ``Sam3Candidate`` nas coordenadas do alvo.
        """
        th, tw = image_rgb.shape[:2]
        self._last_predict_gpu_ms = 0.0
        max_inst = int(
            self.config.get("modelos", {})
            .get("grupo_a_sam", {})
            .get("max_instancias_por_imagem", 100)
        )

        if not positive_crops:
            cands = self._run_single_canvas(image_rgb, text_prompt=text_prompt, boxes_labels=())
            self._last_predict_gpu_ms += float(getattr(self, "_last_pass_latency_ms", 0.0))
        else:
            # [EN] Partition K exemplars into bounded chunks to control composite canvas width & VRAM | [PT-BR] Particiona K exemplares em lotes para controlar largura da tela e VRAM
            all_cands: List[Sam3Candidate] = []
            chunks: List[Sequence[Tuple[np.ndarray, Tuple[int, int, int, int]]]] = [
                positive_crops[i : i + max_exemplars_per_pass]
                for i in range(0, len(positive_crops), max_exemplars_per_pass)
            ]
            for chunk in chunks:
                canvas, panel_w, boxes_labels = build_exemplar_composite_canvas(
                    image_rgb, positive_crops=chunk
                )
                raw = self._run_single_canvas(
                    canvas, text_prompt=text_prompt, boxes_labels=boxes_labels
                )
                self._last_predict_gpu_ms += float(getattr(self, "_last_pass_latency_ms", 0.0))
                all_cands.extend(_crop_candidates_from_composite(raw, panel_w, tw, th))
            cands = apply_mask_nms(all_cands, iou_threshold=0.65, max_instances=max_inst)

        return apply_mask_nms(cands, iou_threshold=0.65, max_instances=max_inst)

    def refine_boxes(
        self,
        image_rgb: np.ndarray,
        boxes_xyxy: Sequence[Tuple[float, float, float, float]],
    ) -> List[Tuple[np.ndarray, float]]:
        """
        [EN] Refines detector bounding boxes ``(x1, y1, x2, y2)`` into binary masks and scores.
        Used downstream by the hybrid YOLO -> SAM pipeline in Group C.
        Args:
            image_rgb: Target RGB image ``(H, W, 3)``.
            boxes_xyxy: Input bounding boxes in pixel coordinates.
        Returns:
            List of ``(binary_mask_2d, confidence_score)`` tuples aligned with input boxes.

        [PT-BR] Refina caixas delimitadoras ``(x1, y1, x2, y2)`` em máscaras binárias e scores.
        Utilizado pelo pipeline híbrido YOLO -> SAM do Grupo C.
        Parâmetros:
            image_rgb: Imagem alvo RGB ``(H, W, 3)``.
            boxes_xyxy: Caixas de entrada em coordenadas de pixel.
        Retorno:
            Lista de tuplas ``(mascara_binaria_2d, score)`` alinhadas às caixas de entrada.
        """
        raise NotImplementedError


def _download_sam3_assets_from_hf(repo_id: str, hf_token: Optional[str]) -> Tuple[Optional[Path], Optional[Path]]:
    """
    [EN] Downloads SAM 3 / 3.1 checkpoint weights and optional BPE vocabulary via ``huggingface_hub``.
    Note: Requires accepting the Meta SAM License on Hugging Face and providing ``HF_TOKEN``.
    Args:
        repo_id: Hugging Face model repository ID.
        hf_token: Access token from environment variable ``HF_TOKEN``.
    Returns:
        Tuple ``(checkpoint_path, bpe_vocab_path)`` (each may be ``None`` if absent).

    [PT-BR] Baixa checkpoint (``.pt``/``.safetensors``) e vocabulário BPE via ``huggingface_hub``.
    Nota: Exige aceite da Meta SAM License no Hugging Face e variável ``HF_TOKEN``.
    Parâmetros:
        repo_id: ID do repositório no Hugging Face.
        hf_token: Token de acesso obtido de ``HF_TOKEN``.
    Retorno:
        Tupla ``(checkpoint_path, bpe_vocab_path)`` (podem ser ``None`` se ausentes).
    """
    from huggingface_hub import HfApi, hf_hub_download  # type: ignore

    api = HfApi(token=hf_token)
    files = api.list_repo_files(repo_id=repo_id, token=hf_token)
    preferred_names = (
        "sam3.1_multiplex.pt",
        "sam3.pt",
        "model.safetensors",
    )
    ckpt_name: Optional[str] = None
    for cand in preferred_names:
        if cand in files:
            ckpt_name = cand
            break
    if ckpt_name is None:
        pt_files = [f for f in files if f.endswith(".pt") or f.endswith(".safetensors")]
        if pt_files:
            ckpt_name = sorted(pt_files)[0]

    ckpt_path: Optional[Path] = None
    if ckpt_name is not None:
        ckpt_path = Path(hf_hub_download(repo_id=repo_id, filename=ckpt_name, token=hf_token))

    bpe_path: Optional[Path] = None
    bpe_files = [f for f in files if "bpe" in f.lower() and (f.endswith(".txt.gz") or f.endswith(".txt"))]
    if bpe_files:
        bpe_path = Path(hf_hub_download(repo_id=repo_id, filename=bpe_files[0], token=hf_token))
    return ckpt_path, bpe_path


class NativeSam3Backend(BaseSam3Backend):
    """
    [EN] Native inference backend powered by official ``facebookresearch/sam3``.
    Features AMP ``bfloat16`` autocasting (when supported by CUDA), single-image backbone
    feature reuse across prompts, chunked mask interpolation for 6 GB VRAM safety, and
    compressed ``.npz`` raw-pass caching that preserves measured GPU latencies.

    [PT-BR] Backend nativo usando o repositório oficial ``facebookresearch/sam3``.
    Suporta AMP ``bfloat16`` (quando suportado em CUDA), reuso do backbone visual entre
    prompts, interpolação em lotes para caber em 6 GB de VRAM e cache bruto ``.npz``
    comprimido preservando latências medidas em GPU.
    """

    def __init__(self, repo_id: str, config: dict, device: str, hf_token: Optional[str]) -> None:
        """
        [EN] Builds the native SAM 3 / 3.1 model, processor, and disk raw-cache directory.
        Args:
            repo_id: Hugging Face repository ID.
            config: Loaded experiment YAML dictionary.
            device: Target execution device (e.g., ``"cuda"`` or ``"cpu"``).
            hf_token: Optional Hugging Face access token.
        Returns:
            None.

        [PT-BR] Instancia modelo nativo SAM 3 / 3.1, processador e diretório de cache bruto.
        Parâmetros:
            repo_id: ID do repositório no Hugging Face.
            config: Dicionário YAML carregado do experimento.
            device: Dispositivo de execução (ex.: ``"cuda"`` ou ``"cpu"``).
            hf_token: Token de acesso Hugging Face opcional.
        Retorno:
            Nenhum.
        """
        super().__init__(repo_id=repo_id, config=config)
        import torch
        from sam3.model_builder import build_sam3_image_model  # type: ignore
        from sam3.model.sam3_image_processor import Sam3Processor  # type: ignore

        self.device = device
        # [EN] Select bfloat16 AMP when requested and hardware-supported, else fall back to float32 | [PT-BR] Seleciona AMP bfloat16 quando suportado pelo hardware
        self.dtype = (
            torch.bfloat16
            if (
                device.startswith("cuda")
                and str(config.get("modelos", {}).get("grupo_a_sam", {}).get("precisao_inferencia", "bfloat16")) == "bfloat16"
                and torch.cuda.is_bf16_supported()
            )
            else torch.float32
        )
        ckpt_path, bpe_path = _download_sam3_assets_from_hf(repo_id, hf_token)
        build_kwargs: Dict[str, Any] = {
            "device": device,
            "eval_mode": True,
            "enable_inst_interactivity": False,
            "load_from_HF": ckpt_path is None,
        }
        if ckpt_path is not None:
            build_kwargs["checkpoint_path"] = str(ckpt_path)
        if bpe_path is not None:
            build_kwargs["bpe_path"] = str(bpe_path)

        self.model = build_sam3_image_model(**build_kwargs)
        self.model.eval()
        self.processor = Sam3Processor(self.model, confidence_threshold=RAW_INSTANCE_SCORE_FLOOR)
        self._warmed_up: bool = False
        self._last_img_key: Optional[str] = None
        self._last_img_state: Optional[Tuple[int, int, Dict[str, Any]]] = None
        self._last_pass_latency_ms: float = 0.0
        cache_root = resolve_project_path(
            config.get("caminhos", {}).get("cache_predicoes_dir", "cache_predicoes")
        )
        self._disk_raw_cache_dir = cache_root / "_sam_raw_cache" / _sanitize_slug(repo_id)
        self._disk_raw_cache_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_info = {
            "backend": "native_sam3",
            "repo_id": repo_id,
            "checkpoint_arquivo": ckpt_path.name if ckpt_path else "hf_auto",
            "checkpoint_sha256": compute_file_sha256_cached(ckpt_path) if ckpt_path else None,
            "precisao": str(self.dtype),
            "enable_inst_interactivity": False,
        }

    def _canvas_cache_key(
        self,
        canvas_rgb: np.ndarray,
        text_prompt: Optional[str],
        boxes_labels: Sequence[Tuple[float, float, float, float, bool]],
    ) -> Tuple[str, str]:
        """
        [EN] Builds deterministic SHA-1 cache keys for the image backbone and full prompt pass.
        Args:
            canvas_rgb: Input RGB canvas.
            text_prompt: Optional text prompt.
            boxes_labels: Optional box prompt tuples.
        Returns:
            Tuple ``(img_sha1, full_pass_sha1)``.

        [PT-BR] Gera chaves SHA-1 determinísticas para o backbone da imagem e para o passe completo.
        Parâmetros:
            canvas_rgb: Tela de entrada RGB.
            text_prompt: Prompt textual opcional.
            boxes_labels: Tuplas opcionais de caixas de prompt.
        Retorno:
            Tupla ``(img_sha1, full_pass_sha1)``.
        """
        img_sha1 = hashlib.sha1(np.ascontiguousarray(canvas_rgb).tobytes()).hexdigest()
        boxes_sig = ";".join(
            f"{b[0]:.1f},{b[1]:.1f},{b[2]:.1f},{b[3]:.1f},{int(b[4])}" for b in boxes_labels
        )
        full_sig = f"{self.repo_id}|{img_sha1}|{text_prompt or ''}|{boxes_sig}|{RAW_INSTANCE_SCORE_FLOOR}"
        return img_sha1, hashlib.sha1(full_sig.encode("utf-8")).hexdigest()

    def _load_disk_raw_cache(
        self, pass_key: str, h: int, w: int
    ) -> Optional[Tuple[List[Sam3Candidate], float]]:
        """
        [EN] Loads bit-packed raw candidates and recorded GPU latency from compressed ``.npz``.
        Args:
            pass_key: SHA-1 key identifying the exact model+image+prompt pass.
            h: Expected image height.
            w: Expected image width.
        Returns:
            Tuple ``(candidates, gpu_latency_ms)`` if cached, else ``None``.

        [PT-BR] Carrega candidatos empacotados e latência GPU medida de cache ``.npz`` comprimido.
        Parâmetros:
            pass_key: Chave SHA-1 identificando o passe modelo+imagem+prompt.
            h: Altura esperada da imagem.
            w: Largura esperada da imagem.
        Retorno:
            Tupla ``(candidates, gpu_latency_ms)`` se encontrado em cache; senão ``None``.
        """
        npz_path = self._disk_raw_cache_dir / f"{pass_key}.npz"
        if not npz_path.is_file():
            return None
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                gpu_latency_ms = float(data["gpu_latency_ms"][0])
                scores = data["scores"]
                boxes_xyxy = data["boxes_xyxy"]
                crop_bboxes = data["crop_bboxes"]
                shapes = data["shapes"]
                packed_lengths = data["packed_lengths"]
                packed_blob = data["packed_blob"]
            cands: List[Sam3Candidate] = []
            offset = 0
            for i in range(int(scores.shape[0])):
                plen = int(packed_lengths[i])
                packed_slice = np.array(
                    packed_blob[offset : offset + plen], dtype=np.uint8, copy=True
                )
                offset += plen
                sh = (int(shapes[i, 0]), int(shapes[i, 1]))
                if sh != (h, w):
                    continue
                bx = boxes_xyxy[i]
                cb = crop_bboxes[i]
                cands.append(
                    Sam3Candidate.from_crop(
                        shape=sh,
                        crop_bbox=(int(cb[0]), int(cb[1]), int(cb[2]), int(cb[3])),
                        packed=packed_slice,
                        score=float(scores[i]),
                        box_xyxy=(float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])),
                    )
                )
            return cands, gpu_latency_ms
        except Exception:
            return None

    def _save_disk_raw_cache(
        self, pass_key: str, cands: Sequence[Sam3Candidate], gpu_latency_ms: float
    ) -> None:
        """
        [EN] Atomically persists bit-packed raw candidates and GPU latency to ``_sam_raw_cache/*.npz``.
        Writes to a temporary file first and renames atomically to prevent partial cache corruption.
        Args:
            pass_key: SHA-1 key identifying the pass.
            cands: Raw ``Sam3Candidate`` sequence.
            gpu_latency_ms: Measured forward-pass GPU time in milliseconds.
        Returns:
            None.

        [PT-BR] Persiste atomicamente candidatos empacotados e latência GPU em ``_sam_raw_cache/*.npz``.
        Grava primeiro em arquivo temporário e renomeia para evitar corrupção parcial do cache.
        Parâmetros:
            pass_key: Chave SHA-1 do passe.
            cands: Sequência bruta de ``Sam3Candidate``.
            gpu_latency_ms: Tempo medido de forward em GPU (ms).
        Retorno:
            Nenhum.
        """
        npz_path = self._disk_raw_cache_dir / f"{pass_key}.npz"
        tmp_path = self._disk_raw_cache_dir / f"{pass_key}.tmp.npz"
        if cands:
            packed_parts = [np.asarray(c._packed, dtype=np.uint8).ravel() for c in cands]
            packed_blob = (
                np.concatenate(packed_parts)
                if packed_parts
                else np.zeros(0, dtype=np.uint8)
            )
            packed_lengths = np.array([int(p.size) for p in packed_parts], dtype=np.int32)
            scores = np.array([float(c.score) for c in cands], dtype=np.float32)
            boxes_xyxy = np.array([c.box_xyxy for c in cands], dtype=np.float32).reshape((-1, 4))
            crop_bboxes = np.array([c._crop_bbox for c in cands], dtype=np.int32).reshape((-1, 4))
            shapes = np.array([c._shape for c in cands], dtype=np.int32).reshape((-1, 2))
        else:
            packed_blob = np.zeros(0, dtype=np.uint8)
            packed_lengths = np.zeros(0, dtype=np.int32)
            scores = np.zeros(0, dtype=np.float32)
            boxes_xyxy = np.zeros((0, 4), dtype=np.float32)
            crop_bboxes = np.zeros((0, 4), dtype=np.int32)
            shapes = np.zeros((0, 2), dtype=np.int32)
        try:
            with tmp_path.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    gpu_latency_ms=np.array([float(gpu_latency_ms)], dtype=np.float64),
                    scores=scores,
                    boxes_xyxy=boxes_xyxy,
                    crop_bboxes=crop_bboxes,
                    shapes=shapes,
                    packed_lengths=packed_lengths,
                    packed_blob=packed_blob,
                )
            tmp_path.replace(npz_path)
        except OSError:
            tmp_path.unlink(missing_ok=True)

    def _forward_grounding_chunked(
        self, state: Dict[str, Any], out_h: int, out_w: int
    ) -> List[Sam3Candidate]:
        """
        [EN] Runs ``forward_grounding`` and bilinearly upsamples predicted masks in small chunks
        (4 masks/batch) to avoid VRAM spikes on 6 GB GPUs.
        Args:
            state: Processor state containing backbone features and geometric prompt.
            out_h: Output mask height.
            out_w: Output mask width.
        Returns:
            List of ``Sam3Candidate`` objects exceeding ``confidence_threshold``.

        [PT-BR] Executa ``forward_grounding`` interpolando máscaras em lotes (4 máscaras/lote)
        para evitar picos de VRAM em GPUs de 6 GB.
        Parâmetros:
            state: Estado do processador contendo features do backbone e prompt geométrico.
            out_h: Altura da máscara de saída.
            out_w: Largura da máscara de saída.
        Retorno:
            Lista de ``Sam3Candidate`` acima de ``confidence_threshold``.
        """
        import torch
        from sam3.model import box_ops  # type: ignore
        from sam3.model.data_misc import interpolate  # type: ignore

        outputs = self.processor.model.forward_grounding(
            backbone_out=state["backbone_out"],
            find_input=self.processor.find_stage,
            geometric_prompt=state["geometric_prompt"],
            find_target=None,
        )
        out_bbox = outputs["pred_boxes"]
        out_logits = outputs["pred_logits"]
        out_masks = outputs["pred_masks"]
        out_probs = out_logits.sigmoid()
        presence_score = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
        out_probs = (out_probs * presence_score).squeeze(-1)

        keep = out_probs > self.processor.confidence_threshold
        scores_t = out_probs[keep]
        masks_t = out_masks[keep]
        boxes_t = box_ops.box_cxcywh_to_xyxy(out_bbox[keep])
        scale_fct = torch.tensor(
            [out_w, out_h, out_w, out_h], device=boxes_t.device, dtype=boxes_t.dtype
        )
        boxes_t = boxes_t * scale_fct[None, :]
        del outputs, out_bbox, out_logits, out_masks, out_probs, presence_score, keep

        n_kept = int(scores_t.shape[0])
        if n_kept == 0:
            return []

        max_raw_keep = min(
            60,
            int(
                self.config.get("modelos", {})
                .get("grupo_a_sam", {})
                .get("max_instancias_por_imagem", 100)
            ),
        )
        if n_kept > max_raw_keep:
            top_scores, top_idx = torch.topk(scores_t, k=max_raw_keep, largest=True, sorted=True)
            scores_t = top_scores
            masks_t = masks_t[top_idx]
            boxes_t = boxes_t[top_idx]
            n_kept = int(scores_t.shape[0])
        elif n_kept > 1:
            order = torch.argsort(scores_t, descending=True)
            scores_t = scores_t[order]
            masks_t = masks_t[order]
            boxes_t = boxes_t[order]

        scores_np = scores_t.detach().float().cpu().numpy().reshape(-1)
        boxes_np = boxes_t.detach().float().cpu().numpy()

        cands: List[Sam3Candidate] = []
        chunk_sz = 4
        for start in range(0, n_kept, chunk_sz):
            sub_logits = masks_t[start : start + chunk_sz].unsqueeze(1)
            sub_bin = (
                interpolate(
                    sub_logits,
                    (out_h, out_w),
                    mode="bilinear",
                    align_corners=False,
                )
                .sigmoid()[:, 0]
                > 0.5
            )
            sub_np = sub_bin.detach().cpu().numpy()
            del sub_logits, sub_bin
            for local_i in range(sub_np.shape[0]):
                idx = start + local_i
                m = sub_np[local_i]
                if not np.any(m):
                    continue
                bx = boxes_np[idx]
                cands.append(
                    Sam3Candidate(
                        mask=m,
                        score=float(scores_np[idx]),
                        box_xyxy=(float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])),
                    )
                )
            del sub_np
        del masks_t, scores_t, boxes_t
        return cands

    def _run_single_canvas(
        self,
        canvas_rgb: np.ndarray,
        text_prompt: Optional[str],
        boxes_labels: Sequence[Tuple[float, float, float, float, bool]],
    ) -> List[Sam3Candidate]:
        """
        [EN] Executes a single-canvas native SAM 3 / 3.1 forward pass with AMP ``bfloat16``,
        CUDA synchronization, single-image backbone caching, and disk raw-cache persistence.
        Args:
            canvas_rgb: Input RGB canvas ``(H, W, 3)``.
            text_prompt: Optional English concept prompt (defaults to ``"visual"`` for box-only).
            boxes_labels: Optional box prompt tuples ``(x1, y1, x2, y2, is_positive)``.
        Returns:
            List of raw ``Sam3Candidate`` detections.

        [PT-BR] Executa um passe nativo SAM 3 / 3.1 com AMP ``bfloat16``, sincronização CUDA,
        cache de backbone da imagem atual e persistência em cache bruto em disco.
        Parâmetros:
            canvas_rgb: Tela RGB de entrada ``(H, W, 3)``.
            text_prompt: Prompt textual opcional em inglês (usa ``"visual"`` quando só há caixas).
            boxes_labels: Tuplas opcionais de caixas ``(x1, y1, x2, y2, is_positive)``.
        Retorno:
            Lista de detecções brutas ``Sam3Candidate``.
        """
        import torch

        ch, cw = canvas_rgb.shape[:2]
        img_sha1, pass_key = self._canvas_cache_key(canvas_rgb, text_prompt, boxes_labels)
        cached = self._load_disk_raw_cache(pass_key, ch, cw)
        if cached is not None:
            self._last_pass_latency_ms = cached[1]
            return cached[0]

        use_cuda_sync = self.device.startswith("cuda") and torch.cuda.is_available()
        if use_cuda_sync:
            if torch.cuda.memory_reserved() > 4.5 * (1024.0 ** 3):
                torch.cuda.empty_cache()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        # [EN] Inference without gradients + bfloat16 autocast when enabled | [PT-BR] Inferência sem gradientes + autocast bfloat16 quando habilitado
        with torch.inference_mode(), torch.autocast(
            device_type="cuda" if self.device.startswith("cuda") else "cpu",
            dtype=self.dtype,
            enabled=self.dtype == torch.bfloat16,
        ):
            if self._last_img_key == img_sha1 and self._last_img_state is not None:
                raw_h, raw_w, clean_backbone = self._last_img_state
                state: Dict[str, Any] = {
                    "original_height": raw_h,
                    "original_width": raw_w,
                    "backbone_out": dict(clean_backbone),
                }
            else:
                self._last_img_state = None
                self._last_img_key = None
                pil_img = Image.fromarray(canvas_rgb)
                raw_state = self.processor.set_image(pil_img)
                clean_backbone = dict(raw_state["backbone_out"])
                self._last_img_key = img_sha1
                self._last_img_state = (
                    int(raw_state["original_height"]),
                    int(raw_state["original_width"]),
                    clean_backbone,
                )
                state = {
                    "original_height": int(raw_state["original_height"]),
                    "original_width": int(raw_state["original_width"]),
                    "backbone_out": dict(clean_backbone),
                }

            prompt_str = text_prompt if text_prompt else "visual"
            text_outputs = self.processor.model.backbone.forward_text(
                [prompt_str], device=self.processor.device
            )
            state["backbone_out"].update(text_outputs)
            state["geometric_prompt"] = self.processor.model._get_dummy_prompt()

            for x1, y1, x2, y2, is_pos in boxes_labels:
                cx = ((x1 + x2) * 0.5) / float(max(1, cw))
                cy = ((y1 + y2) * 0.5) / float(max(1, ch))
                bw = max(1.0, x2 - x1) / float(max(1, cw))
                bh = max(1.0, y2 - y1) / float(max(1, ch))
                box_t = torch.tensor(
                    [cx, cy, bw, bh], device=self.processor.device, dtype=torch.float32
                ).view(1, 1, 4)
                lbl_t = torch.tensor(
                    [bool(is_pos)], device=self.processor.device, dtype=torch.bool
                ).view(1, 1)
                state["geometric_prompt"].append_boxes(box_t, lbl_t)

            out = self._forward_grounding_chunked(state, ch, cw)

        if use_cuda_sync:
            torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) * 1000.0
        self._last_pass_latency_ms = gpu_ms
        self._save_disk_raw_cache(pass_key, out, gpu_ms)
        return out

    def refine_boxes(
        self,
        image_rgb: np.ndarray,
        boxes_xyxy: Sequence[Tuple[float, float, float, float]],
    ) -> List[Tuple[np.ndarray, float]]:
        """
        [EN] Refines each bounding box into a single highest-scoring mask using native SAM 3/3.1
        under ``bfloat16`` AMP autocasting while encoding the image backbone only once.
        Args:
            image_rgb: Target RGB image ``(H, W, 3)``.
            boxes_xyxy: Sequence of ``(x1, y1, x2, y2)`` boxes in pixel coordinates.
        Returns:
            List of ``(binary_mask_2d, score)`` tuples.

        [PT-BR] Refina cada caixa delimitadora na máscara de maior score usando SAM 3/3.1 nativo
        sob autocast AMP ``bfloat16``, codificando o backbone da imagem apenas uma vez.
        Parâmetros:
            image_rgb: Imagem alvo RGB ``(H, W, 3)``.
            boxes_xyxy: Sequência de caixas ``(x1, y1, x2, y2)`` em pixels.
        Retorno:
            Lista de tuplas ``(mascara_binaria_2d, score)``.
        """
        import torch

        if not boxes_xyxy:
            return []
        pil_img = Image.fromarray(image_rgb)
        th, tw = image_rgb.shape[:2]
        refined: List[Tuple[np.ndarray, float]] = []
        with torch.inference_mode(), torch.autocast(
            device_type="cuda" if self.device.startswith("cuda") else "cpu",
            dtype=self.dtype,
            enabled=self.dtype == torch.bfloat16,
        ):
            raw_state = self.processor.set_image(pil_img)
            clean_backbone = dict(raw_state["backbone_out"])
            text_outputs = self.processor.model.backbone.forward_text(
                ["visual"], device=self.processor.device
            )
            clean_backbone.update(text_outputs)
            for bx in boxes_xyxy:
                cx = (0.5 * (bx[0] + bx[2])) / float(max(1, tw))
                cy = (0.5 * (bx[1] + bx[3])) / float(max(1, th))
                bw = max(1.0, bx[2] - bx[0]) / float(max(1, tw))
                bh = max(1.0, bx[3] - bx[1]) / float(max(1, th))
                b_state: Dict[str, Any] = {
                    "original_height": th,
                    "original_width": tw,
                    "backbone_out": dict(clean_backbone),
                    "geometric_prompt": self.processor.model._get_dummy_prompt(),
                }
                box_t = torch.tensor(
                    [cx, cy, bw, bh], device=self.processor.device, dtype=torch.float32
                ).view(1, 1, 4)
                lbl_t = torch.tensor(
                    [True], device=self.processor.device, dtype=torch.bool
                ).view(1, 1)
                b_state["geometric_prompt"].append_boxes(box_t, lbl_t)
                cands = self._forward_grounding_chunked(b_state, th, tw)
                if cands:
                    best = max(cands, key=lambda c: float(c.score))
                    refined.append((best.mask, float(best.score)))
                else:
                    refined.append((np.zeros((th, tw), dtype=bool), 0.0))
        return refined


class TransformersSam3Backend(BaseSam3Backend):
    """
    [EN] Alternative inference backend via Hugging Face ``transformers`` (``Sam3Model`` +
    ``Sam3Processor``), providing cross-platform portability when native ``sam3`` is unavailable.

    [PT-BR] Backend alternativo via Hugging Face ``transformers`` (``Sam3Model`` +
    ``Sam3Processor``), garantindo portabilidade quando o pacote nativo ``sam3`` não está instalado.
    """

    def __init__(self, repo_id: str, config: dict, device: str, hf_token: Optional[str]) -> None:
        """
        [EN] Loads ``Sam3Processor`` and ``Sam3Model`` in ``bfloat16`` (CUDA) or ``float32``.
        Args:
            repo_id: Hugging Face repository ID.
            config: Loaded experiment YAML dictionary.
            device: Target execution device.
            hf_token: Optional Hugging Face access token.
        Returns:
            None.

        [PT-BR] Carrega ``Sam3Processor`` e ``Sam3Model`` em ``bfloat16`` (CUDA) ou ``float32``.
        Parâmetros:
            repo_id: ID do repositório no Hugging Face.
            config: Dicionário YAML carregado do experimento.
            device: Dispositivo de execução.
            hf_token: Token de acesso Hugging Face opcional.
        Retorno:
            Nenhum.
        """
        super().__init__(repo_id=repo_id, config=config)
        import torch
        from transformers import Sam3Model, Sam3Processor  # type: ignore

        self.device = device
        self.dtype = (
            torch.bfloat16
            if (
                device.startswith("cuda")
                and str(config.get("modelos", {}).get("grupo_a_sam", {}).get("precisao_inferencia", "bfloat16")) == "bfloat16"
                and torch.cuda.is_bf16_supported()
            )
            else torch.float32
        )
        self.processor = Sam3Processor.from_pretrained(repo_id, token=hf_token)
        self.model = Sam3Model.from_pretrained(repo_id, token=hf_token, torch_dtype=self.dtype).to(device)
        self.model.eval()
        self.checkpoint_info = {
            "backend": "transformers_sam3",
            "repo_id": repo_id,
            "precisao": str(self.dtype),
        }

    def _run_single_canvas(
        self,
        canvas_rgb: np.ndarray,
        text_prompt: Optional[str],
        boxes_labels: Sequence[Tuple[float, float, float, float, bool]],
    ) -> List[Sam3Candidate]:
        """
        [EN] Runs single-canvas instance segmentation via ``transformers.Sam3Model``.
        Args:
            canvas_rgb: Input RGB canvas ``(H, W, 3)``.
            text_prompt: Optional English concept prompt.
            boxes_labels: Optional box prompts ``(x1, y1, x2, y2, is_positive)``.
        Returns:
            List of raw ``Sam3Candidate`` detections.

        [PT-BR] Executa segmentação de instâncias em uma tela via ``transformers.Sam3Model``.
        Parâmetros:
            canvas_rgb: Tela de entrada RGB ``(H, W, 3)``.
            text_prompt: Prompt textual conceitual opcional em inglês.
            boxes_labels: Prompts opcionais de caixas ``(x1, y1, x2, y2, is_positive)``.
        Retorno:
            Lista de detecções brutas ``Sam3Candidate``.
        """
        import torch

        pil_img = Image.fromarray(canvas_rgb)
        proc_kwargs: Dict[str, Any] = {"images": pil_img, "return_tensors": "pt"}
        if text_prompt:
            proc_kwargs["text"] = text_prompt
        if boxes_labels:
            proc_kwargs["input_boxes"] = [[[b[0], b[1], b[2], b[3]] for b in boxes_labels]]
            proc_kwargs["input_boxes_labels"] = [[1 if b[4] else 0 for b in boxes_labels]]

        inputs = self.processor(**proc_kwargs).to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)

        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=RAW_INSTANCE_SCORE_FLOOR,
            mask_threshold=0.5,
            target_sizes=inputs.get("original_sizes").tolist(),
        )[0]
        masks_np = (
            results["masks"].detach().float().cpu().numpy()
            if results["masks"].is_floating_point()
            else results["masks"].detach().cpu().numpy()
        )
        boxes_np = results["boxes"].detach().float().cpu().numpy()
        scores_np = results["scores"].detach().float().cpu().numpy()

        out: List[Sam3Candidate] = []
        for idx, sc in enumerate(scores_np):
            m = masks_np[idx] > 0.5
            if not np.any(m):
                continue
            bx = boxes_np[idx]
            out.append(
                Sam3Candidate(
                    mask=m,
                    score=float(sc),
                    box_xyxy=(float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])),
                )
            )
        return out

    def refine_boxes(
        self,
        image_rgb: np.ndarray,
        boxes_xyxy: Sequence[Tuple[float, float, float, float]],
    ) -> List[Tuple[np.ndarray, float]]:
        """
        [EN] Refines detector bounding boxes individually via ``transformers.Sam3Model``.
        Args:
            image_rgb: Target RGB image ``(H, W, 3)``.
            boxes_xyxy: Sequence of bounding boxes ``(x1, y1, x2, y2)``.
        Returns:
            List of ``(binary_mask_2d, score)`` tuples.

        [PT-BR] Refina caixas delimitadoras individualmente via ``transformers.Sam3Model``.
        Parâmetros:
            image_rgb: Imagem alvo RGB ``(H, W, 3)``.
            boxes_xyxy: Sequência de caixas ``(x1, y1, x2, y2)``.
        Retorno:
            Lista de tuplas ``(mascara_binaria_2d, score)``.
        """
        import torch

        if not boxes_xyxy:
            return []
        th, tw = image_rgb.shape[:2]
        pil_img = Image.fromarray(image_rgb)
        refined: List[Tuple[np.ndarray, float]] = []
        for bx in boxes_xyxy:
            inputs = self.processor(
                images=pil_img,
                text=None,
                input_boxes=[[[float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])]]],
                input_boxes_labels=[[1]],
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                outputs = self.model(**inputs)
            res = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=0.05,
                mask_threshold=0.5,
                target_sizes=inputs.get("original_sizes").tolist(),
            )[0]
            if len(res["scores"]) > 0:
                best_idx = int(torch.argmax(res["scores"]).item())
                m_t = res["masks"][best_idx]
                m = (m_t.detach().float().cpu().numpy() if m_t.is_floating_point() else m_t.detach().cpu().numpy()) > 0.5
                sc = float(res["scores"][best_idx].item())
                refined.append((m, sc))
            else:
                refined.append((np.zeros((th, tw), dtype=bool), 0.0))
        return refined


def build_sam3_backend(
    repo_id: str,
    config: dict,
    backend_choice: str = "auto",
    device: str = "cuda",
) -> BaseSam3Backend:
    """
    [EN] Factory instantiating the preferred SAM 3 / SAM 3.1 backend (``native`` first in
    ``auto`` mode, with fallback to ``transformers``), reading ``HF_TOKEN`` from env.
    Args:
        repo_id: Hugging Face repository ID.
        config: Loaded experiment YAML dictionary.
        backend_choice: One of ``"auto"``, ``"native"``, or ``"transformers"``.
        device: Execution device string.
    Returns:
        Concrete ``BaseSam3Backend`` instance.

    [PT-BR] Instancia o backend SAM 3 / SAM 3.1 adequado (``native`` preferencial no modo
    ``auto``, com fallback para ``transformers``), lendo ``HF_TOKEN`` do ambiente.
    Parâmetros:
        repo_id: ID do repositório no Hugging Face.
        config: Dicionário YAML carregado do experimento.
        backend_choice: Um entre ``"auto"``, ``"native"`` ou ``"transformers"``.
        device: String do dispositivo de execução.
    Retorno:
        Instância concreta de ``BaseSam3Backend``.
    """
    hf_token = get_hf_token(config)
    if backend_choice in ("auto", "native"):
        try:
            return NativeSam3Backend(repo_id=repo_id, config=config, device=device, hf_token=hf_token)
        except Exception as exc:
            if backend_choice == "native":
                raise RuntimeError(f"Falha ao inicializar backend nativo 'sam3' para '{repo_id}': {exc}") from exc

    if backend_choice in ("auto", "transformers"):
        try:
            return TransformersSam3Backend(repo_id=repo_id, config=config, device=device, hf_token=hf_token)
        except Exception as exc:
            raise RuntimeError(
                f"Falha ao inicializar backend 'transformers' para '{repo_id}'. "
                f"Verifique instalação de 'sam3' ou 'transformers' e o HF_TOKEN no .env: {exc}"
            ) from exc

    raise ValueError(f"Backend SAM desconhecido: '{backend_choice}'.")


# ==============================================================================
# [EN] Group A Experiment Execution & CLI Orchestration
# [PT-BR] Execução de Experimentos do Grupo A e Orquestração CLI
# ==============================================================================
def _load_positive_crop_tuples(
    assets: Sequence[dict],
) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """
    [EN] Loads RGB arrays and tight bounding boxes for single-plant visual-exemplar crops.
    Args:
        assets: Asset dictionaries returned by ``ensure_fewshot_seed_assets``.
    Returns:
        List of ``(crop_rgb, bbox_xyxy)`` tuples.

    [PT-BR] Carrega tuplas ``(imagem_rgb, bbox_xyxy)`` dos recortes de planta única.
    Parâmetros:
        assets: Dicionários de ativos retornados por ``ensure_fewshot_seed_assets``.
    Retorno:
        Lista de tuplas ``(crop_rgb, bbox_xyxy)``.
    """
    out: List[Tuple[np.ndarray, Tuple[int, int, int, int]]] = []
    for item in assets:
        bgr = cv2.imread(str(item["planta_unica_jpg"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Erro ao ler exemplar '{item['planta_unica_jpg']}'.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out.append((rgb, tuple(int(v) for v in item["crop_bbox_xyxy"])))
    return out


def _read_rgb_image(path: Path) -> np.ndarray:
    """
    [EN] Reads an image from disk and converts BGR (OpenCV) to RGB uint8.
    Args:
        path: Path to the image file.
    Returns:
        RGB ``np.ndarray`` of shape ``(H, W, 3)``.

    [PT-BR] Lê imagem do disco e converte BGR (OpenCV) para array RGB ``uint8``.
    Parâmetros:
        path: Caminho do arquivo de imagem.
    Retorno:
        Array RGB ``np.ndarray`` de forma ``(H, W, 3)``.
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Erro ao ler imagem '{format_portable_path(path)}'.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _sanitize_slug(text: str) -> str:
    """
    [EN] Converts arbitrary prompt/repo text into a filesystem-safe lowercase slug.
    Args:
        text: Input label or prompt string.
    Returns:
        Alphanumeric/underscore slug string.

    [PT-BR] Converte texto arbitrário de prompt/repositório em slug seguro para nomes de pasta.
    Parâmetros:
        text: Rótulo ou string de prompt de entrada.
    Retorno:
        String slug contendo apenas caracteres alfanuméricos e sublinhado.
    """
    return "".join(ch if ch.isalnum() else "_" for ch in text.strip().lower()).strip("_")


def execute_sam_experiment(
    backend: BaseSam3Backend,
    config: dict,
    split_records: Dict[str, List[dict]],
    morph_params: mve.ParametrosMorfologia,
    modelo_tag: str,
    repo_id: str,
    regime: str,
    seed: int,
    k: Optional[int],
    prompt_text: Optional[str],
    prompt_idx: Optional[int],
    calibration_metric: str,
    max_exemplars_per_pass: int,
    device: str,
) -> Path:
    """
    [EN] Runs a complete Group A experiment cell:
      1) Skips deterministically if ``resumo_execucao.json`` already exists;
      2) Infers ``val_calibracao`` and calibrates confidence threshold (except raw veg mask V);
      3) Runs controlled GPU warm-up (first pass only) and benchmarks ``teste_30``;
      4) Persists masks, RLE instances, vegetation mask V (when applicable), summary, and index.
    Args:
        backend: Loaded SAM 3 / SAM 3.1 backend instance.
        config: Loaded experiment YAML dictionary.
        split_records: Dataset split dictionary from ``load_split_records``.
        morph_params: Shared morphological filtering parameters.
        modelo_tag: Short tag (``"sam31"`` or ``"sam3"``).
        repo_id: Full Hugging Face repository ID.
        regime: One of the four experimental regimes.
        seed: Random/sampling seed.
        k: Support size K for few-shot regimes (else ``None``).
        prompt_text: English text prompt (for T or T+I regimes).
        prompt_idx: 1-based prompt index for experiment ID formatting.
        calibration_metric: Objective used during validation threshold calibration.
        max_exemplars_per_pass: Exemplars packed per composite canvas.
        device: Execution device string.
    Returns:
        Path to ``resumo_execucao.json``.

    [PT-BR] Executa uma célula completa do Grupo A:
      1) Pula deterministicamente se ``resumo_execucao.json`` já existir;
      2) Infere ``val_calibracao`` e calibra o limiar (exceto máscara total V);
      3) Executa warm-up controlado em GPU (apenas na primeira passagem) e mede ``teste_30``;
      4) Persiste máscaras, instâncias RLE, máscara V (quando aplicável), resumo e índice.
    Parâmetros:
        backend: Instância carregada do backend SAM 3 / SAM 3.1.
        config: Dicionário YAML carregado do experimento.
        split_records: Dicionário de splits retornado por ``load_split_records``.
        morph_params: Parâmetros morfológicos compartilhados.
        modelo_tag: Rótulo curto (``"sam31"`` ou ``"sam3"``).
        repo_id: ID completo do repositório no Hugging Face.
        regime: Um dos quatro regimes experimentais.
        seed: Semente aleatória/de amostragem.
        k: Número K de exemplares para regimes few-shot (ou ``None``).
        prompt_text: Prompt textual em inglês (para regimes T ou T+I).
        prompt_idx: Índice 1-based do prompt para compor o ID do experimento.
        calibration_metric: Função-objetivo usada na calibração em validação.
        max_exemplars_per_pass: Exemplares agrupados por tela composta.
        device: String do dispositivo de execução.
    Retorno:
        Caminho de ``resumo_execucao.json``.
    """
    set_global_seed(seed)
    caminhos = config.get("caminhos", {})
    cache_root = resolve_project_path(caminhos.get("cache_predicoes_dir", "cache_predicoes"))
    sam_cfg = config.get("modelos", {}).get("grupo_a_sam", {})
    bench_cfg = config.get("benchmark_desempenho", {})

    threshold_grid = [float(x) for x in sam_cfg.get("limiar_confianca_grid", [0.20, 0.30, 0.40, 0.50])]
    default_threshold = float(sam_cfg.get("limiar_confianca_padrao", 0.30))
    warmup_runs = int(bench_cfg.get("warmup_execucoes", 10))
    use_cuda = bool(bench_cfg.get("sincronizar_cuda", True)) and device.startswith("cuda")

    positive_crops: List[Tuple[np.ndarray, Tuple[int, int, int, int]]] = []
    support_ids: List[str] = []

    if regime in ("few_shot_exemplar", "texto_mais_exemplar"):
        assert k is not None
        support_assets = ensure_fewshot_seed_assets(config, split_records, k=k, seed=seed)
        positive_crops = _load_positive_crop_tuples(support_assets)
        support_ids = [a["image_id"] for a in support_assets]

    veg_prompts: List[str] = []
    if regime == "mascara_vegetacao_v_sam31":
        veg_prompts = list(
            config.get("prompts_sam", {}).get(
                "prompts_vegetacao_v", ["green plant foliage", "green leaves and weeds"]
            )
        )

    parts = ["grupoA", modelo_tag, regime]
    if prompt_idx is not None:
        parts.append(f"p{prompt_idx:02d}")
    elif prompt_text:
        parts.append(_sanitize_slug(prompt_text)[:24])
    if k is not None:
        parts.append(f"K{k:02d}")
    parts.append(f"seed{seed}")
    exp_id = "__".join(parts)
    exp_dir = cache_root / exp_id
    resumo_existing = exp_dir / "resumo_execucao.json"
    if resumo_existing.is_file():
        try:
            with resumo_existing.open("r", encoding="utf-8") as handle:
                prev_meta = json.load(handle)
            if prev_meta.get("experimento_id"):
                print(f"[SAM][SKIP] {exp_id} já executado em GPU.")
                return resumo_existing
        except Exception:
            pass

    def infer_image(jpg_path: Path) -> List[Sam3Candidate]:
        rgb = _read_rgb_image(jpg_path)
        if regime == "mascara_vegetacao_v_sam31":
            combined: List[Sam3Candidate] = []
            total_gpu_ms = 0.0
            for vp in veg_prompts:
                combined.extend(backend.predict(rgb, text_prompt=vp))
                total_gpu_ms += float(getattr(backend, "_last_predict_gpu_ms", 0.0))
            infer_image._last_latency_override_ms = total_gpu_ms  # type: ignore[attr-defined]
            return apply_mask_nms(combined, iou_threshold=0.70, max_instances=200)
        res_cands = backend.predict(
            rgb,
            text_prompt=prompt_text,
            positive_crops=positive_crops,
            max_exemplars_per_pass=max_exemplars_per_pass,
        )
        infer_image._last_latency_override_ms = float(getattr(backend, "_last_predict_gpu_ms", 0.0))  # type: ignore[attr-defined]
        return res_cands

    val_records = split_records["val_calibracao"]
    test_records = split_records["teste_30"]

    apply_morph = regime != "mascara_vegetacao_v_sam31"

    def _flush_split_cache(
        split_name: str,
        recs: Sequence[dict],
        pred_map: Dict[str, List[Sam3Candidate]],
    ) -> None:
        for rec in recs:
            cands = pred_map[rec["image_id"]]
            mask_path = save_image_prediction_cache(
                exp_dir=exp_dir,
                split_name=split_name,
                rec=rec,
                candidates=cands,
                threshold=calibrated_thr,
                morph_params=morph_params,
                apply_morph=apply_morph,
            )
            if regime == "mascara_vegetacao_v_sam31":
                veg_dir = cache_root / "mascara_vegetacao_sam31" / split_name
                veg_dir.mkdir(parents=True, exist_ok=True)
                veg_out = veg_dir / f"{rec['image_id']}_V_sam31.png"
                veg_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if veg_img is not None:
                    cv2.imwrite(str(veg_out), veg_img)

    val_preds: Dict[str, List[Sam3Candidate]] = {
        rec["image_id"]: infer_image(rec["jpg_path"]) for rec in val_records
    }
    if regime == "mascara_vegetacao_v_sam31":
        # Para máscara total V, não calibrar contra rótulo exclusivo da cultura; usa limiar padrão
        calibrated_thr = default_threshold
        cal_history: List[Dict[str, float]] = []
    else:
        calibrated_thr, cal_history = calibrate_threshold_on_val(
            val_predictions=val_preds,
            val_records=val_records,
            threshold_grid=threshold_grid,
            metric_name=calibration_metric,
            morph_params=morph_params,
            default_threshold=default_threshold,
        )

    _flush_split_cache("val_calibracao", val_records, val_preds)
    val_preds.clear()
    gc.collect()

    effective_warmup = (
        min(warmup_runs, 2)
        if not getattr(backend, "_warmed_up", False)
        else 0
    )
    warmup_paths = [r["jpg_path"] for r in val_records]
    test_preds, benchmark = measure_inference_with_warmup(
        infer_fn=infer_image,
        warmup_paths=warmup_paths,
        eval_records=test_records,
        warmup_runs=effective_warmup,
        use_cuda=use_cuda,
    )
    backend._warmed_up = True  # type: ignore[attr-defined]

    _flush_split_cache("teste_30", test_records, test_preds)
    test_preds.clear()
    gc.collect()

    versions = collect_runtime_versions(checkpoint_info=backend.checkpoint_info)
    metadata = {
        "experimento_id": exp_id,
        "grupo": "A",
        "modelo": modelo_tag,
        "variante": repo_id,
        "repo_id": repo_id,
        "regime": regime,
        "k": k,
        "seed": seed,
        "prompt": " | ".join(veg_prompts) if veg_prompts else prompt_text,
        "limiar_calibrado": calibrated_thr,
        "metrica_calibracao": calibration_metric,
        "n_val": len(val_records),
        "n_teste": len(test_records),
        "tempo_treino_s": 0.0,
    }
    resumo_path = save_experiment_outputs(
        cache_root=cache_root,
        exp_dir=exp_dir,
        metadata=metadata,
        benchmark=benchmark,
        versions=versions,
        calibration_history=cal_history,
        extra={
            "support_image_ids": support_ids,
        },
    )
    print(
        f"[SAM] {exp_id} | thr={calibrated_thr:.2f} | "
        f"lat={benchmark['latencia_media_ms']:.2f} ms | VRAM={benchmark['vram_pico_mb']:.1f} MB"
    )
    return resumo_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """
    [EN] Parses command-line arguments for Group A (SAM 3.1 / SAM 3) inference.
    Args:
        argv: Optional argument sequence (defaults to ``sys.argv[1:]``).
    Returns:
        Parsed ``argparse.Namespace``.

    [PT-BR] Analisa argumentos CLI para inferência do Grupo A (SAM 3.1 / SAM 3).
    Parâmetros:
        argv: Sequência opcional de argumentos (padrão: ``sys.argv[1:]``).
    Retorno:
        ``argparse.Namespace`` analisado.
    """
    parser = argparse.ArgumentParser(
        description="Inferência e calibração de SAM 3.1 e SAM 3 (Grupo A) no dataset SunPatiens."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Caminho relativo para config_experimento.yaml.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("sam31", "sam3", "all"),
        default=["all"],
        help="Modelos do Grupo A a executar (padrão: all -> sam31 e sam3).",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=(
            "zero_shot_texto",
            "few_shot_exemplar",
            "texto_mais_exemplar",
            "mascara_vegetacao_v_sam31",
            "all",
        ),
        default=["all"],
        help="Regimes experimentais a executar (padrão: all).",
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=None,
        help="Subconjunto de valores K para few-shot (padrão: config_experimento.yaml).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Subconjunto de seeds (padrão: config_experimento.yaml [42..46]).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "native", "transformers"),
        default="auto",
        help="Backend de execução SAM 3 / SAM 3.1.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Dispositivo de execução (padrão: cuda se disponível, senão cpu).",
    )
    parser.add_argument(
        "--calibration-metric",
        choices=("f1", "recall", "recall_com_piso_precisao", "iou"),
        default="f1",
        help="Critério de seleção do limiar em val_calibracao.",
    )
    parser.add_argument(
        "--max-exemplars-per-pass",
        type=int,
        default=8,
        help="Máximo de exemplares visuais por tela composta antes de NMS entre lotes.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    [EN] Main CLI entry point orchestrating all selected Group A models and regimes.
    Loads ``.env`` (``HF_TOKEN``), YAML config, splits, executes each experiment cell,
    releases CUDA memory between models, and exports ``outputs/latencia_vram_sam31.csv``.
    Args:
        argv: Optional CLI argument sequence.
    Returns:
        Process exit code (``0`` on success).

    [PT-BR] Ponto de entrada CLI principal orquestrando modelos e regimes do Grupo A.
    Carrega ``.env`` (``HF_TOKEN``), YAML, splits, executa cada célula experimental,
    libera memória CUDA entre modelos e exporta ``outputs/latencia_vram_sam31.csv``.
    Parâmetros:
        argv: Sequência opcional de argumentos CLI.
    Retorno:
        Código de saída do processo (``0`` em sucesso).
    """
    args = parse_args(argv)
    load_dotenv_safe(PROJECT_ROOT / ".env")
    config = load_experiment_config(resolve_project_path(args.config))
    morph_params = get_morphology_params(config)
    split_records = load_split_records(config)

    sam_cfg = config.get("modelos", {}).get("grupo_a_sam", {})
    exp_cfg = config.get("experimento", {})
    prompts_cfg = config.get("prompts_sam", {})

    k_values = args.k_values if args.k_values is not None else [int(k) for k in exp_cfg.get("k_valores", [1, 3, 5, 10, 20])]
    seeds = args.seeds if args.seeds is not None else [int(s) for s in exp_cfg.get("seeds", [42, 43, 44, 45, 46])]
    seed_principal = int(exp_cfg.get("seed_principal", 42))
    prompts_texto = list(prompts_cfg.get("prompts_texto_sunpatiens", ["sunpatiens plant"]))
    prompt_principal = str(prompts_cfg.get("prompt_principal", prompts_texto[0]))

    if args.device:
        device = args.device
    else:
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    selected_models: List[Tuple[str, str, List[str]]] = []
    want_all_models = "all" in args.models
    if want_all_models or "sam31" in args.models:
        selected_models.append(
            (
                "sam31",
                str(os.getenv("HF_REPO_ID") or sam_cfg.get("repo_id", "facebook/sam3.1")),
                list(sam_cfg.get("regimes_sam31", [])),
            )
        )
    if want_all_models or "sam3" in args.models:
        selected_models.append(
            (
                "sam3",
                str(sam_cfg.get("baseline_sam3_repo_id", "facebook/sam3")),
                list(sam_cfg.get("regimes_sam3", [])),
            )
        )

    requested_regimes = set(args.regimes)
    run_all_regimes = "all" in requested_regimes

    for modelo_tag, repo_id, allowed_regimes in selected_models:
        backend = build_sam3_backend(
            repo_id=repo_id,
            config=config,
            backend_choice=args.backend,
            device=device,
        )
        active_regimes = [
            r for r in allowed_regimes if run_all_regimes or r in requested_regimes
        ]
        for regime in active_regimes:
            if regime == "zero_shot_texto":
                for p_idx, p_txt in enumerate(prompts_texto, start=1):
                    execute_sam_experiment(
                        backend=backend,
                        config=config,
                        split_records=split_records,
                        morph_params=morph_params,
                        modelo_tag=modelo_tag,
                        repo_id=repo_id,
                        regime=regime,
                        seed=seed_principal,
                        k=None,
                        prompt_text=p_txt,
                        prompt_idx=p_idx,
                        calibration_metric=args.calibration_metric,
                        max_exemplars_per_pass=args.max_exemplars_per_pass,
                        device=device,
                    )
            elif regime in ("few_shot_exemplar", "texto_mais_exemplar"):
                p_txt = prompt_principal if regime == "texto_mais_exemplar" else None
                for k_val in k_values:
                    for seed_val in seeds:
                        execute_sam_experiment(
                            backend=backend,
                            config=config,
                            split_records=split_records,
                            morph_params=morph_params,
                            modelo_tag=modelo_tag,
                            repo_id=repo_id,
                            regime=regime,
                            seed=seed_val,
                            k=k_val,
                            prompt_text=p_txt,
                            prompt_idx=None,
                            calibration_metric=args.calibration_metric,
                            max_exemplars_per_pass=args.max_exemplars_per_pass,
                            device=device,
                        )
            elif regime == "mascara_vegetacao_v_sam31":
                execute_sam_experiment(
                    backend=backend,
                    config=config,
                    split_records=split_records,
                    morph_params=morph_params,
                    modelo_tag=modelo_tag,
                    repo_id=repo_id,
                    regime=regime,
                    seed=seed_principal,
                    k=None,
                    prompt_text=None,
                    prompt_idx=None,
                    calibration_metric=args.calibration_metric,
                    max_exemplars_per_pass=args.max_exemplars_per_pass,
                    device=device,
                )
        del backend
        gc.collect()
        if device.startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    cache_root = resolve_project_path(
        config.get("caminhos", {}).get("cache_predicoes_dir", "cache_predicoes")
    )
    index_csv = cache_root / "indice_experimentos.csv"
    out_dir = resolve_project_path(
        config.get("caminhos", {}).get("resultados_dir", "outputs")
    )
    if index_csv.is_file():
        out_dir.mkdir(parents=True, exist_ok=True)
        with index_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = [r for r in csv.DictReader(handle) if str(r.get("grupo", "")).strip() == "A"]
        if rows:
            with (out_dir / "latencia_vram_sam31.csv").open(
                "w", encoding="utf-8-sig", newline=""
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=list(INDEX_CSV_COLUMNS))
                writer.writeheader()
                for r in rows:
                    writer.writerow(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
