#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[EN] Unified Training, Fine-Tuning, and Inference Pipeline for Baselines (Groups B and C).

Scientific Objective:
    Executes controlled, single-GPU training/fine-tuning, validation-only threshold calibration,
    and benchmarking for every supervised, open-vocabulary, and hybrid baseline defined in
    ``fontes/config_experimento.yaml`` for direct comparison against Group A (SAM 3.1 / SAM 3,
    ``inferencia_sam31.py``) on SunPatiens segmentation:
      - Group B (Supervised):
          * YOLOv8-seg (``yolov8n-seg``, ``yolov8s-seg``, ``yolov8m-seg``)
          * YOLO11-seg (``yolo11n-seg``, ``yolo11s-seg``, ``yolo11m-seg``)
          * Mask R-CNN ResNet-50-FPN (``COCO_V1`` weights)
          * U-Net ResNet-34 (``segmentation_models_pytorch``, ``imagenet`` weights, with
            native ``torchvision`` fallback)
      - Group C (Open-Vocabulary & Hybrid):
          * Grounding DINO + SAM (``IDEA-Research/grounding-dino-base`` + ``facebook/sam-vit-huge``)
          * YOLOE (``yoloe-11s-seg``: zero-shot text, few-shot visual prompt, full-supervision)
          * Hybrid YOLO -> SAM (``yolo11s-seg`` boxes + bbox dilation + ``facebook/sam3.1``
            refinement with optional ``facebook/sam-vit-base`` fallback)

Supported Experimental Regimes:
    i)   ``few_shot`` / ``few_shot_exemplar`` using the EXACT SAME K exemplars and 5 seeds
         (42..46) as SAM 3.1 / SAM 3;
    ii)  ``full_supervision`` trained on ``treino_efetivo`` with early stopping strictly on
         ``val_calibracao``;
    iii) ``zero_shot_texto`` open-vocabulary text prompting where supported.

Manuscript Section / Table Mapping:
    - Methodology (Section 2): Baseline architectures, training hyperparameters, early stopping
      on ``val_calibracao``, identical morphological post-processing, and warm-up benchmarking.
    - Results (Groups B & C tables/figures): Full-supervision ceilings, few-shot scaling vs.
      Group A, open-vocabulary/hybrid trade-offs, and latency/VRAM efficiency
      (``outputs/treino_baselines_metricas.csv``).

Inputs:
    - ``fontes/config_experimento.yaml``: Baseline definitions, prompt lists, and grids.
    - ``Sumpatiens_70_30/manifest_split_70_30.csv``: Deterministic 70/30 split manifest.
    - ``Sumpatiens_FewShot/manifest_fewshot_seeds.json``: Fixed K-shot seed samplings.
    - ``.env`` (optional): ``HF_TOKEN`` environment variable for gated SAM/Hugging Face repos.

Outputs:
    - ``checkpoints/<experimento_id>/``: Best trained checkpoints (``.pt``) + ``.sha256`` sidecar.
    - ``cache_predicoes/<experimento_id>/<split>/<image_id>_mask.png``: Final binary union mask.
    - ``cache_predicoes/<experimento_id>/<split>/<image_id>_instances.json``: RLE 'C' instances.
    - ``cache_predicoes/<experimento_id>/<split>/<image_id>_prob.png``: Probability maps (U-Net).
    - ``cache_predicoes/<experimento_id>/resumo_execucao.json``: Calibration, latency/VRAM, versions.
    - ``cache_predicoes/indice_experimentos.csv``: Master experiment registry.
    - ``outputs/treino_baselines_metricas.csv``: Filtered Groups B & C benchmark table.

Environment & Licensing Notices:
    - Hugging Face Token (``.env``): Gated SAM repositories used by Grounding DINO + SAM or
      the hybrid YOLO -> SAM refiner require ``HF_TOKEN`` supplied via environment / ``.env``
      (never hardcoded or committed).
    - Meta SAM License: SAM / SAM 3.1 weights are subject to the Meta SAM License terms.

CLI Examples:
    # Run all Group B supervised baselines across all regimes
    python fontes/treino_baselines.py --models grupo_b --regimes all

    # Run YOLO11s-seg few-shot for K=1,5 and seed 42
    python fontes/treino_baselines.py --models yolo11_seg --yolo-variants yolo11s-seg --regimes few_shot --k-values 1 5 --seeds 42

    # Run hybrid YOLO -> SAM with explicit SAM v1 fallback refiner
    python fontes/treino_baselines.py --models hibrido_yolo_sam --regimes full_supervision --sam-refiner-fallback

Metadata:
    - Authors: <PREENCHER AUTORES>
    - Repository DOI: <DEFINIR DOI>
    - Dataverse DOI: <DEFINIR DATAVERSE DOI>
    - License: MIT (Code)

---

[PT-BR] Treino, Ajuste Fino e Inferência Unificada de Baselines (Grupos B e C).

Objetivo Científico:
    Executa treino/ajuste fino controlado em GPU única, calibração de limiar estritamente em
    ``val_calibracao`` e benchmark de desempenho para todos os baselines supervisionados,
    open-vocabulary e híbridos definidos em ``fontes/config_experimento.yaml``, permitindo
    comparação direta com o Grupo A (SAM 3.1 / SAM 3, ``inferencia_sam31.py``):
      - Grupo B (Supervisionados):
          * YOLOv8-seg (``yolov8n-seg``, ``yolov8s-seg``, ``yolov8m-seg``)
          * YOLO11-seg (``yolo11n-seg``, ``yolo11s-seg``, ``yolo11m-seg``)
          * Mask R-CNN ResNet-50-FPN (pesos ``COCO_V1``)
          * U-Net ResNet-34 (``segmentation_models_pytorch``, pesos ``imagenet``, com
            fallback nativo ``torchvision``)
      - Grupo C (Open-Vocabulary e Híbridos):
          * Grounding DINO + SAM (``IDEA-Research/grounding-dino-base`` + ``facebook/sam-vit-huge``)
          * YOLOE (``yoloe-11s-seg``: zero-shot texto, few-shot exemplar visual e full-supervision)
          * Híbrido YOLO -> SAM (``yolo11s-seg`` + dilatação de caixa + refinamento
            ``facebook/sam3.1`` com fallback opcional ``facebook/sam-vit-base``)

Regimes Suportados:
    i)   ``few_shot`` / ``few_shot_exemplar`` com os MESMOS K exemplos e 5 seeds (42..46) do SAM;
    ii)  ``full_supervision`` (``treino_efetivo`` com early stopping em ``val_calibracao``);
    iii) ``zero_shot_texto`` (open-vocabulary por texto quando aplicável).

Mapeamento de Seções e Tabelas do Manuscrito:
    - Metodologia (Seção 2): Arquiteturas de baseline, hiperparâmetros, early stopping em
      ``val_calibracao``, pós-processamento morfológico idêntico e benchmark com warm-up.
    - Resultados (tabelas e figuras dos Grupos B e C): Teto de supervisão completa, curvas
      few-shot vs. Grupo A, baselines open-vocabulary/híbridos e eficiência latência/VRAM
      (``outputs/treino_baselines_metricas.csv``).

Entradas:
    - ``fontes/config_experimento.yaml``: Definições de baselines, prompts e grades.
    - ``Sumpatiens_70_30/manifest_split_70_30.csv``: Manifesto determinístico 70/30.
    - ``Sumpatiens_FewShot/manifest_fewshot_seeds.json``: Amostragens fixas K-shot por seed.
    - ``.env`` (opcional): Variável ``HF_TOKEN`` para repositórios SAM restritos no Hugging Face.

Saídas:
    - ``checkpoints/<experimento_id>/``: Melhores checkpoints (``.pt``) + sidecar ``.sha256``.
    - ``cache_predicoes/<experimento_id>/<split>/<image_id>_mask.png``: Máscara binária final.
    - ``cache_predicoes/<experimento_id>/<split>/<image_id>_instances.json``: Instâncias RLE 'C'.
    - ``cache_predicoes/<experimento_id>/<split>/<image_id>_prob.png``: Mapas de prob. (U-Net).
    - ``cache_predicoes/<experimento_id>/resumo_execucao.json``: Calibração, latência/VRAM, versões.
    - ``cache_predicoes/indice_experimentos.csv``: Índice mestre consolidado.
    - ``outputs/treino_baselines_metricas.csv``: Tabela filtrada dos Grupos B e C.

Notas de Ambiente e Licenciamento:
    - Token Hugging Face (``.env``): Repositórios SAM usados por Grounding DINO + SAM ou pelo
      refinador híbrido YOLO -> SAM exigem ``HF_TOKEN`` via ambiente / ``.env``.
    - Licença Meta SAM: Pesos SAM / SAM 3.1 estão sujeitos aos termos da Meta SAM License.

Exemplos de Uso (CLI):
    # Executar todos os baselines supervisionados do Grupo B
    python fontes/treino_baselines.py --models grupo_b --regimes all

    # Executar YOLO11s-seg few-shot para K=1,5 e seed 42
    python fontes/treino_baselines.py --models yolo11_seg --yolo-variants yolo11s-seg --regimes few_shot --k-values 1 5 --seeds 42

    # Executar híbrido YOLO -> SAM com refinador fallback SAM v1
    python fontes/treino_baselines.py --models hibrido_yolo_sam --regimes full_supervision --sam-refiner-fallback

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
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image


# ==============================================================================
# [EN] Project Paths & Shared Helper Utilities
# [PT-BR] Caminhos do Projeto e Utilitários Compartilhados
# ==============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
FONTES_DIR: Path = Path(__file__).resolve().parent
if str(FONTES_DIR) not in sys.path:
    sys.path.insert(0, str(FONTES_DIR))

import conversao_formatos as cf
import inferencia_sam31 as sam_pipe
import mascara_vegetacao_exclusao as mve


# [EN] Default YAML config path shared with Group A inference | [PT-BR] Caminho YAML padrão compartilhado com a inferência do Grupo A
DEFAULT_CONFIG_PATH: Path = FONTES_DIR / "config_experimento.yaml"


def _slug(text: str) -> str:
    """
    [EN] Converts an arbitrary identifier into a filesystem-safe lowercase slug.
    Args:
        text: Input identifier string.
    Returns:
        Normalized alphanumeric/underscore slug.

    [PT-BR] Converte identificador arbitrário para slug seguro em nomes de pasta.
    Parâmetros:
        text: String identificadora de entrada.
    Retorno:
        Slug normalizado com caracteres alfanuméricos e sublinhado.
    """
    return "".join(ch if ch.isalnum() else "_" for ch in text.strip().lower()).strip("_")


def _release_cuda_memory() -> None:
    """
    [EN] Forces Python garbage collection and clears the PyTorch CUDA caching allocator
    between single-GPU baseline runs to prevent fragmentation and OOM errors.
    Returns:
        None.

    [PT-BR] Libera referências Python e esvazia o cache CUDA entre execuções em GPU única
    para evitar fragmentação de memória e erros OOM.
    Retorno:
        Nenhum.
    """
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _experiment_already_done(config: dict, exp_id: str, force: bool = False) -> Optional[Path]:
    """
    [EN] Checks whether a completed ``resumo_execucao.json`` already exists for ``exp_id``
    so long baseline sweeps can resume idempotently.
    Args:
        config: Loaded experiment YAML dictionary.
        exp_id: Deterministic experiment identifier.
        force: If ``True``, bypasses the check and forces re-execution.
    Returns:
        Path to ``resumo_execucao.json`` if done, else ``None``.

    [PT-BR] Retorna o caminho de ``resumo_execucao.json`` se o experimento já tiver sido
    concluído, permitindo retomada idempotente da suíte de baselines.
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
        exp_id: Identificador determinístico do experimento.
        force: Se ``True``, ignora o cache e força reexecução.
    Retorno:
        Caminho de ``resumo_execucao.json`` se concluído; senão ``None``.
    """
    if force:
        return None
    import json

    cache_root = sam_pipe.resolve_project_path(
        config.get("caminhos", {}).get("cache_predicoes_dir", "cache_predicoes")
    )
    resumo_path = cache_root / exp_id / "resumo_execucao.json"
    if not resumo_path.is_file():
        return None
    try:
        with resumo_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        if meta.get("experimento_id"):
            print(f"[SKIP] {exp_id} já executado em GPU.")
            return resumo_path
    except Exception:
        pass
    return None


def build_experiment_id(
    grupo: str,
    modelo: str,
    regime: str,
    seed: int,
    k: Optional[int] = None,
    prompt_idx: Optional[int] = None,
    prompt_text: Optional[str] = None,
) -> str:
    """
    [EN] Builds a unique, deterministic directory identifier under ``cache_predicoes/``.
    Args:
        grupo: Experiment group letter (``"B"`` or ``"C"``).
        modelo: Model variant name.
        regime: Experimental regime label.
        seed: Random/sampling seed.
        k: Optional K-shot support size.
        prompt_idx: Optional 1-based text prompt index.
        prompt_text: Optional text prompt string (truncated fallback when index omitted).
    Returns:
        Canonical experiment ID string separated by double underscores (``"__"``).

    [PT-BR] Gera identificador determinístico único para o diretório em ``cache_predicoes/``.
    Parâmetros:
        grupo: Letra do grupo experimental (``"B"`` ou ``"C"``).
        modelo: Nome da variante do modelo.
        regime: Rótulo do regime experimental.
        seed: Semente aleatória/de amostragem.
        k: Número K opcional de exemplares few-shot.
        prompt_idx: Índice 1-based opcional do prompt textual.
        prompt_text: Texto opcional do prompt (fallback truncado sem índice).
    Retorno:
        String canônica do ID separada por duplo sublinhado (``"__"``).
    """
    parts = [f"grupo{grupo.upper()}", _slug(modelo), _slug(regime)]
    if prompt_idx is not None:
        parts.append(f"p{prompt_idx:02d}")
    elif prompt_text:
        parts.append(_slug(prompt_text)[:24])
    if k is not None:
        parts.append(f"K{k:02d}")
    parts.append(f"seed{seed}")
    return "__".join(parts)


def _configure_ultralytics_root() -> None:
    """
    [EN] Configures Ultralytics global ``datasets_dir`` to ``PROJECT_ROOT`` so relative
    paths inside generated ``dataset.yaml`` files resolve consistently across machines.
    Returns:
        None.

    [PT-BR] Garante que o Ultralytics resolva caminhos relativos de ``dataset.yaml`` a
    partir de ``PROJECT_ROOT`` em qualquer ambiente de execução.
    Retorno:
        Nenhum.
    """
    for mod_name, attr_name in (("ultralytics.utils", "SETTINGS"), ("ultralytics", "settings")):
        try:
            mod = __import__(mod_name, fromlist=[attr_name])
            getattr(mod, attr_name).update({"datasets_dir": str(PROJECT_ROOT)})
        except Exception:
            pass


# ==============================================================================
# [EN] Split Preparation & Unified Post-Training Evaluation
# [PT-BR] Preparação de Splits e Avaliação Pós-Treino Unificada
# ==============================================================================
def get_train_and_val_records(
    config: dict,
    split_records: Dict[str, List[dict]],
    regime: str,
    k: Optional[int],
    seed: int,
    fewshot_source: str = "cena_isolada",
) -> Tuple[List[dict], List[dict]]:
    """
    [EN] Returns ``(train_records, val_records)`` enforcing strict split parity with Group A:
      - ``full_supervision`` -> full ``treino_efetivo`` split (92 images);
      - ``few_shot`` -> exact K exemplars sampled for ``seed`` in ``manifest_fewshot_seeds.json``.
    Args:
        config: Loaded experiment YAML dictionary.
        split_records: Output of ``sam_pipe.load_split_records``.
        regime: Training regime (``"full_supervision"`` or ``"few_shot"``).
        k: Support size K for few-shot regimes.
        seed: Sampling seed (42..46).
        fewshot_source: ``"cena_isolada"``, ``"planta_unica"``, or ``"ambos"``.
    Returns:
        Tuple ``(train_records, val_calibracao_records)``.

    [PT-BR] Retorna registros ``(treino, val_calibracao)`` respeitando paridade com o Grupo A:
      - ``full_supervision`` -> split ``treino_efetivo`` completo (92 imagens);
      - ``few_shot`` -> exatos K exemplos da seed via ``manifest_fewshot_seeds.json``.
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
        split_records: Saída de ``sam_pipe.load_split_records``.
        regime: Regime de treino (``"full_supervision"`` ou ``"few_shot"``).
        k: Número K de exemplares para regimes few-shot.
        seed: Semente de amostragem (42..46).
        fewshot_source: ``"cena_isolada"``, ``"planta_unica"`` ou ``"ambos"``.
    Retorno:
        Tupla ``(train_records, val_calibracao_records)``.
    """
    val_records = list(split_records["val_calibracao"])
    if regime == "full_supervision":
        return list(split_records["treino_efetivo"]), val_records

    if k is None:
        raise ValueError(f"Regime '{regime}' requer valor inteiro K.")
    assets = sam_pipe.ensure_fewshot_seed_assets(config, split_records, k=k, seed=seed)
    train_records: List[dict] = []
    for asset in assets:
        if fewshot_source in ("cena_isolada", "ambos"):
            img_p = Path(asset["cena_isolada_jpg"])
            js_p = Path(asset["cena_isolada_json"])
            ann = cf.load_labelme_json(js_p)
            w, h = cf.get_image_dimensions(ann, img_p)
            train_records.append(
                {
                    "image_id": f"{asset['image_id']}_cena_isolada",
                    "jpg_path": img_p,
                    "json_path": js_p,
                    "categoria": asset["categoria"],
                    "width": w,
                    "height": h,
                }
            )
        if fewshot_source in ("planta_unica", "ambos"):
            img_p = Path(asset["planta_unica_jpg"])
            js_p = Path(asset["planta_unica_json"])
            ann = cf.load_labelme_json(js_p)
            w, h = cf.get_image_dimensions(ann, img_p)
            train_records.append(
                {
                    "image_id": f"{asset['image_id']}_planta_unica",
                    "jpg_path": img_p,
                    "json_path": js_p,
                    "categoria": asset["categoria"],
                    "width": w,
                    "height": h,
                }
            )
    return train_records, val_records


def ensure_yolo_dataset_yaml(
    config: dict,
    split_records: Dict[str, List[dict]],
    regime: str,
    k: Optional[int],
    seed: int,
    fewshot_source: str = "cena_isolada",
) -> Path:
    """
    [EN] Locates or generates the Ultralytics ``dataset.yaml`` for YOLO-seg / YOLOE runs.
    Exports polygon labels cleanly for ``full_supervision`` or exact ``(k, seed)`` subsets.
    Args:
        config: Loaded experiment YAML dictionary.
        split_records: Output of ``sam_pipe.load_split_records``.
        regime: ``"full_supervision"`` or ``"few_shot"``.
        k: Support size K for few-shot regimes.
        seed: Sampling seed.
        fewshot_source: Single-plant asset representation used for few-shot training.
    Returns:
        Path to the ready-to-use ``dataset.yaml``.

    [PT-BR] Prepara ou localiza o arquivo ``dataset.yaml`` YOLO-seg para treino e validação.
    Exporta rótulos de polígonos para ``full_supervision`` ou subconjuntos ``(k, seed)``.
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
        split_records: Saída de ``sam_pipe.load_split_records``.
        regime: ``"full_supervision"`` ou ``"few_shot"``.
        k: Número K de exemplares para regimes few-shot.
        seed: Semente de amostragem.
        fewshot_source: Representação de planta única usada no treino few-shot.
    Retorno:
        Caminho do arquivo ``dataset.yaml`` pronto para uso.
    """
    caminhos = config.get("caminhos", {})
    yolo_root = sam_pipe.resolve_project_path(
        caminhos.get("yolo_seg_dir", "datasets_convertidos/yolo_seg")
    )
    yolo_root_rel = sam_pipe.format_portable_path(yolo_root)

    if regime == "full_supervision":
        full_yaml = yolo_root / "full_supervision" / "dataset.yaml"
        if full_yaml.is_file():
            return full_yaml
        # Gera se conversao_formatos ainda não tiver sido executado
        for subset_name in ("treino_efetivo", "val_calibracao", "teste_30"):
            pairs = [
                (r["jpg_path"], r["json_path"], r["image_id"])
                for r in split_records[subset_name]
            ]
            cf.export_yolo_and_masks_for_pairs(
                pairs,
                yolo_root / "full_supervision" / "images" / subset_name,
                yolo_root / "full_supervision" / "labels" / subset_name,
                masks_dir=None,
            )
        cf.write_yolo_dataset_yaml(
            full_yaml,
            dataset_root_rel=yolo_root_rel,
            train_rel="full_supervision/images/treino_efetivo",
            val_rel="full_supervision/images/val_calibracao",
            test_rel="full_supervision/images/teste_30",
        )
        return full_yaml

    assert k is not None
    # Garante existência da divisão val_calibracao em yolo_seg
    val_dir = yolo_root / "full_supervision" / "images" / "val_calibracao"
    if not val_dir.is_dir():
        val_pairs = [
            (r["jpg_path"], r["json_path"], r["image_id"])
            for r in split_records["val_calibracao"]
        ]
        cf.export_yolo_and_masks_for_pairs(
            val_pairs,
            val_dir,
            yolo_root / "full_supervision" / "labels" / "val_calibracao",
            masks_dir=None,
        )

    sub_rel = f"fewshot_planta_unica_{fewshot_source}/seed_{seed:02d}/K_{k:02d}"
    target_dir = yolo_root / sub_rel
    target_yaml = target_dir / "dataset.yaml"
    train_recs, _ = get_train_and_val_records(
        config, split_records, regime=regime, k=k, seed=seed, fewshot_source=fewshot_source
    )
    train_pairs = [(r["jpg_path"], r["json_path"], r["image_id"]) for r in train_recs]
    if target_dir.exists():
        shutil.rmtree(target_dir)
    cf.export_yolo_and_masks_for_pairs(
        train_pairs,
        target_dir / "images" / "train",
        target_dir / "labels" / "train",
        masks_dir=None,
    )
    cf.write_yolo_dataset_yaml(
        target_yaml,
        dataset_root_rel=yolo_root_rel,
        train_rel=f"{sub_rel}/images/train",
        val_rel="full_supervision/images/val_calibracao",
        test_rel="full_supervision/images/teste_30",
    )
    return target_yaml


def finalize_baseline_experiment(
    config: dict,
    split_records: Dict[str, List[dict]],
    morph_params: mve.ParametrosMorfologia,
    exp_id: str,
    grupo: str,
    modelo: str,
    variante: str,
    repo_or_ckpt: str,
    regime: str,
    seed: int,
    k: Optional[int],
    prompt_text: Optional[str],
    threshold_grid: Sequence[float],
    default_threshold: float,
    calibration_metric: str,
    infer_fn: Callable[[Path], Tuple[List[sam_pipe.Sam3Candidate], Optional[np.ndarray]]],
    train_time_s: float,
    checkpoint_info: Dict[str, Any],
    device: str,
    is_semantic_prob_model: bool = False,
) -> Path:
    """
    [EN] Unified post-training evaluation and caching pipeline for ALL baselines (Groups B & C):
      1) Calibrates confidence/probability threshold strictly on ``val_calibracao``;
      2) Benchmarks latency (warm-up + ``torch.cuda.synchronize()``) and peak VRAM on ``teste_30``;
      3) Merges predicted instances into a binary union mask with identical morphology;
      4) Persists ``_mask.png``, ``_instances.json``, ``_prob.png`` (U-Net), summary, and index.
    Args:
        config: Loaded experiment YAML dictionary.
        split_records: Output of ``sam_pipe.load_split_records``.
        morph_params: Shared morphological filtering parameters.
        exp_id: Deterministic experiment identifier.
        grupo: Group letter (``"B"`` or ``"C"``).
        modelo: Model family/name.
        variante: Specific variant or repo combination string.
        repo_or_ckpt: Relative checkpoint path or Hugging Face repo ID.
        regime: Experimental regime label.
        seed: Random/sampling seed.
        k: Support size K (or ``None``).
        prompt_text: Text prompt (if open-vocabulary).
        threshold_grid: Candidate thresholds for validation calibration.
        default_threshold: Fallback threshold.
        calibration_metric: Calibration objective name.
        infer_fn: Callable returning ``(candidates, optional_prob_map)``.
        train_time_s: Wall-clock training duration in seconds (``0.0`` for zero-shot).
        checkpoint_info: Dictionary of weights provenance and SHA-256 hash.
        device: Execution device string.
        is_semantic_prob_model: Set ``True`` for pixel-wise probability maps (U-Net).
    Returns:
        Path to ``resumo_execucao.json``.

    [PT-BR] Fluxo unificado pós-treino para TODOS os baselines (Grupos B e C):
      1) Calibra limiar estritamente em ``val_calibracao``;
      2) Mede latência (warm-up + ``torch.cuda.synchronize()``) e pico VRAM em ``teste_30``;
      3) Une instâncias em máscara binária única + morfologia idêntica;
      4) Salva ``_mask.png``, ``_instances.json``, ``_prob.png`` (U-Net), resumo e índice.
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
        split_records: Saída de ``sam_pipe.load_split_records``.
        morph_params: Parâmetros morfológicos compartilhados.
        exp_id: Identificador determinístico do experimento.
        grupo: Letra do grupo (``"B"`` ou ``"C"``).
        modelo: Família/nome do modelo.
        variante: Variante específica ou combinação de repositórios.
        repo_or_ckpt: Caminho relativo do checkpoint ou repo ID do Hugging Face.
        regime: Rótulo do regime experimental.
        seed: Semente aleatória/de amostragem.
        k: Número K de exemplares (ou ``None``).
        prompt_text: Prompt textual (se open-vocabulary).
        threshold_grid: Grade de limiares candidatos para calibração.
        default_threshold: Limiar fallback.
        calibration_metric: Nome da métrica de calibração.
        infer_fn: Função que retorna ``(candidatos, mapa_prob_opcional)``.
        train_time_s: Tempo de treino em segundos (``0.0`` para zero-shot).
        checkpoint_info: Dicionário de proveniência dos pesos e hash SHA-256.
        device: String do dispositivo de execução.
        is_semantic_prob_model: ``True`` para mapas contínuos de probabilidade (U-Net).
    Retorno:
        Caminho de ``resumo_execucao.json``.
    """
    caminhos = config.get("caminhos", {})
    cache_root = sam_pipe.resolve_project_path(
        caminhos.get("cache_predicoes_dir", "cache_predicoes")
    )
    bench_cfg = config.get("benchmark_desempenho", {})
    # [EN] Cap warm-up runs to 2 on single-GPU suites to keep total runtime practical | [PT-BR] Limita warm-up a 2 execuções em GPU única para viabilidade de tempo
    warmup_runs = min(int(bench_cfg.get("warmup_execucoes", 10)), 2)
    use_cuda = (
        bool(bench_cfg.get("sincronizar_cuda", True))
        and device.startswith("cuda")
    )

    val_records = split_records["val_calibracao"]
    test_records = split_records["teste_30"]

    val_cands: Dict[str, List[sam_pipe.Sam3Candidate]] = {}
    val_probs: Dict[str, Optional[np.ndarray]] = {}
    for rec in val_records:
        cands, pmap = infer_fn(rec["jpg_path"])
        val_cands[rec["image_id"]] = cands
        if pmap is not None:
            val_probs[rec["image_id"]] = np.round(np.clip(pmap, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            val_probs[rec["image_id"]] = None

    if is_semantic_prob_model:
        calibrated_thr, cal_history = _calibrate_prob_map_on_val(
            val_probs=val_probs,
            val_records=val_records,
            threshold_grid=threshold_grid,
            metric_name=calibration_metric,
            morph_params=morph_params,
            default_threshold=default_threshold,
        )
    else:
        calibrated_thr, cal_history = sam_pipe.calibrate_threshold_on_val(
            val_predictions=val_cands,
            val_records=val_records,
            threshold_grid=threshold_grid,
            metric_name=calibration_metric,
            morph_params=morph_params,
            default_threshold=default_threshold,
        )

    test_id_by_path: Dict[Path, str] = {r["jpg_path"]: r["image_id"] for r in test_records}
    test_probs: Dict[str, Optional[np.ndarray]] = {}

    def _infer_cands_only(path: Path) -> List[sam_pipe.Sam3Candidate]:
        cands, pmap = infer_fn(path)
        if pmap is not None and path in test_id_by_path:
            test_probs[test_id_by_path[path]] = np.round(np.clip(pmap, 0.0, 1.0) * 255.0).astype(np.uint8)
        return cands

    warmup_paths = [r["jpg_path"] for r in val_records]
    test_cands, benchmark = sam_pipe.measure_inference_with_warmup(
        infer_fn=_infer_cands_only,
        warmup_paths=warmup_paths,
        eval_records=test_records,
        warmup_runs=warmup_runs,
        use_cuda=use_cuda,
    )

    exp_dir = cache_root / exp_id
    for split_name, recs, cands_map, probs_map in (
        ("val_calibracao", val_records, val_cands, val_probs),
        ("teste_30", test_records, test_cands, test_probs),
    ):
        for rec in recs:
            img_id = rec["image_id"]
            pmap_u8 = probs_map.get(img_id)
            pmap_f32 = (pmap_u8.astype(np.float32) / 255.0) if pmap_u8 is not None else None
            cands = cands_map[img_id]
            if is_semantic_prob_model and pmap_f32 is not None:
                cands = _extract_prob_components_as_candidates(pmap_f32, calibrated_thr)
            sam_pipe.save_image_prediction_cache(
                exp_dir=exp_dir,
                split_name=split_name,
                rec=rec,
                candidates=cands,
                threshold=calibrated_thr,
                morph_params=morph_params,
                apply_morph=True,
                prob_map=pmap_f32,
            )

    versions = sam_pipe.collect_runtime_versions(checkpoint_info=checkpoint_info)
    metadata = {
        "experimento_id": exp_id,
        "grupo": grupo,
        "modelo": modelo,
        "variante": variante,
        "repo_id": repo_or_ckpt,
        "regime": regime,
        "k": k,
        "seed": seed,
        "prompt": prompt_text,
        "limiar_calibrado": calibrated_thr,
        "metrica_calibracao": calibration_metric,
        "n_val": len(val_records),
        "n_teste": len(test_records),
        "tempo_treino_s": round(float(train_time_s), 2),
    }
    resumo_path = sam_pipe.save_experiment_outputs(
        cache_root=cache_root,
        exp_dir=exp_dir,
        metadata=metadata,
        benchmark=benchmark,
        versions=versions,
        calibration_history=cal_history,
    )
    print(
        f"[Grupo {grupo}] {exp_id} | thr={calibrated_thr:.2f} | "
        f"treino={train_time_s:.1f}s | lat={benchmark['latencia_media_ms']:.2f} ms | "
        f"VRAM={benchmark['vram_pico_mb']:.1f} MB"
    )
    return resumo_path


def _extract_prob_components_as_candidates(
    prob_map: np.ndarray, threshold: float
) -> List[sam_pipe.Sam3Candidate]:
    """
    [EN] Converts a continuous probability map (U-Net) into 8-connected instance candidates
    so semantic outputs conform to the unified ``_instances.json`` cache schema.
    Args:
        prob_map: 2D float probability array in ``[0, 1]``.
        threshold: Binarization threshold.
    Returns:
        List of ``Sam3Candidate`` objects for components with area >= 10 pixels.

    [PT-BR] Converte mapa de probabilidade contínuo (U-Net) em instâncias conexas (8-vizinhos)
    para compatibilidade com o esquema unificado ``_instances.json``.
    Parâmetros:
        prob_map: Matriz 2D de probabilidades em ``[0, 1]``.
        threshold: Limiar de binarização.
    Retorno:
        Lista de ``Sam3Candidate`` para componentes com área >= 10 pixels.
    """
    bin_u8 = (prob_map >= float(threshold)).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
    cands: List[sam_pipe.Sam3Candidate] = []
    for idx in range(1, num_labels):
        x, y, bw, bh, area = [int(v) for v in stats[idx]]
        if area < 10:
            continue
        comp = labels == idx
        score = float(np.mean(prob_map[comp]))
        cands.append(
            sam_pipe.Sam3Candidate(
                mask=comp,
                score=score,
                box_xyxy=(float(x), float(y), float(x + bw), float(y + bh)),
            )
        )
    return cands


def _calibrate_prob_map_on_val(
    val_probs: Dict[str, Optional[np.ndarray]],
    val_records: Sequence[dict],
    threshold_grid: Sequence[float],
    metric_name: str,
    morph_params: mve.ParametrosMorfologia,
    default_threshold: float,
) -> Tuple[float, List[Dict[str, float]]]:
    """
    [EN] Calibrates the pixel-wise probability threshold for semantic models (U-Net)
    strictly on ``val_calibracao`` with identical morphological post-processing.
    Args:
        val_probs: Mapping ``image_id -> uint8/float probability map``.
        val_records: Validation split image metadata records.
        threshold_grid: Candidate thresholds to evaluate.
        metric_name: Scalar calibration criterion.
        morph_params: Shared morphological filtering parameters.
        default_threshold: Fallback threshold when grid or records are empty.
    Returns:
        Tuple ``(best_threshold, history_rows)``.

    [PT-BR] Calibra limiar de probabilidade binária para modelos semânticos (U-Net)
    estritamente em ``val_calibracao`` com pós-processamento morfológico idêntico.
    Parâmetros:
        val_probs: Mapeamento ``image_id -> mapa de probabilidade uint8/float``.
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

    gold_masks = {
        r["image_id"]: sam_pipe.rasterize_gold_crop_mask(r["json_path"], r["height"], r["width"])
        for r in val_records
    }
    history: List[Dict[str, float]] = []
    best_thr = float(default_threshold)
    best_score = -1.0
    best_recall = -1.0

    for thr in sorted(set(float(t) for t in threshold_grid)):
        precs, recs, f1s, ious = [], [], [], []
        for rec in val_records:
            pmap = val_probs.get(rec["image_id"])
            if pmap is None:
                pred = np.zeros((rec["height"], rec["width"]), dtype=bool)
            else:
                if pmap.dtype == np.uint8:
                    raw_bin = pmap >= int(round(thr * 255.0))
                else:
                    raw_bin = pmap >= thr
                pred = mve.pos_processar_mascara(raw_bin, morph_params)
            m = sam_pipe._compute_binary_pixel_metrics(pred, gold_masks[rec["image_id"]])
            precs.append(m["precision"])
            recs.append(m["recall"])
            f1s.append(m["f1"])
            ious.append(m["iou"])

        mp, mr, mf, mi = map(lambda v: float(np.mean(v)), (precs, recs, f1s, ious))
        val_obj = sam_pipe.score_calibration_objective(
            metric_name=metric_name,
            precision=mp,
            recall=mr,
            f1=mf,
            iou=mi,
        )
        history.append(
            {
                "limiar": float(thr),
                "precision": round(mp, 6),
                "recall": round(mr, 6),
                "f1": round(mf, 6),
                "iou": round(mi, 6),
                "criterio": round(val_obj, 6),
            }
        )
        if (val_obj > best_score + 1e-9) or (
            abs(val_obj - best_score) <= 1e-9 and mr > best_recall + 1e-9
        ):
            best_score = val_obj
            best_recall = mr
            best_thr = float(thr)
    return best_thr, history


def _ultralytics_result_to_candidates(
    result: Any, height: int, width: int
) -> List[sam_pipe.Sam3Candidate]:
    """
    [EN] Converts an Ultralytics ``Result`` object into ``Sam3Candidate`` instances resized
    to original image dimensions ``(height, width)``.
    Args:
        result: Ultralytics prediction result object.
        height: Original image height in pixels.
        width: Original image width in pixels.
    Returns:
        List of ``Sam3Candidate`` objects.

    [PT-BR] Converte objeto Ultralytics ``Result`` para lista de ``Sam3Candidate`` em ``(H, W)``.
    Parâmetros:
        result: Objeto de resultado retornado pelo Ultralytics.
        height: Altura original da imagem em pixels.
        width: Largura original da imagem em pixels.
    Retorno:
        Lista de objetos ``Sam3Candidate``.
    """
    if result.boxes is None or len(result.boxes) == 0:
        return []
    scores = result.boxes.conf.detach().cpu().numpy().reshape(-1)
    boxes = result.boxes.xyxy.detach().cpu().numpy()
    masks_obj = getattr(result, "masks", None)
    if masks_obj is None or masks_obj.data is None:
        return []
    masks_np = masks_obj.data.detach().cpu().numpy()

    out: List[sam_pipe.Sam3Candidate] = []
    for idx, sc in enumerate(scores):
        m = masks_np[idx] > 0.5
        if m.shape[:2] != (height, width):
            m = cv2.resize(m.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        if not np.any(m):
            continue
        bx = boxes[idx]
        out.append(
            sam_pipe.Sam3Candidate(
                mask=m,
                score=float(sc),
                box_xyxy=(float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])),
            )
        )
    return out


# ==============================================================================
# [EN] Group B: YOLOv8-seg & YOLO11-seg (and YOLOE Full-Supervision via Ultralytics)
# [PT-BR] Grupo B: YOLOv8-seg e YOLO11-seg (e YOLOE Full-Supervision via Ultralytics)
# ==============================================================================

def run_yolo_seg_experiment(
    config: dict,
    split_records: Dict[str, List[dict]],
    morph_params: mve.ParametrosMorfologia,
    family_key: str,
    variante: str,
    weights_pt: str,
    regime: str,
    seed: int,
    k: Optional[int],
    fewshot_source: str,
    calibration_metric: str,
    device: str,
    grupo: str = "B",
    epochs_override: Optional[int] = None,
    patience_override: Optional[int] = None,
    force: bool = False,
) -> Path:
    """
    [EN] Trains, SHA-256 hashes the best checkpoint, and evaluates YOLOv8-seg, YOLO11-seg,
    or supervised YOLOE with early stopping strictly monitored on ``val_calibracao``.
    Args:
        config: Loaded experiment YAML dictionary.
        split_records: Dataset split dictionary.
        morph_params: Shared morphological filtering parameters.
        family_key: YAML family key (``"yolov8_seg"``, ``"yolo11_seg"``, or ``"yoloe"``).
        variante: Variant identifier (e.g., ``"yolo11s-seg"``).
        weights_pt: Initial pretrained weights filename (``.pt``).
        regime: ``"few_shot"`` or ``"full_supervision"``.
        seed: Random/sampling seed.
        k: Support size K for few-shot runs (or ``None``).
        fewshot_source: Single-plant asset representation.
        calibration_metric: Validation threshold calibration objective.
        device: Target device string.
        grupo: Group label (``"B"`` for YOLO, ``"C"`` for YOLOE).
        epochs_override: Optional epoch cap override.
        patience_override: Optional early-stopping patience override.
        force: Force re-execution even if cached summary exists.
    Returns:
        Path to ``resumo_execucao.json``.

    [PT-BR] Treina, calcula hash SHA-256 do melhor checkpoint e avalia YOLOv8-seg, YOLO11-seg
    ou YOLOE supervisionado com early stopping monitorado estritamente em ``val_calibracao``.
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
        split_records: Dicionário de splits do dataset.
        morph_params: Parâmetros morfológicos compartilhados.
        family_key: Chave da família no YAML (``"yolov8_seg"``, ``"yolo11_seg"`` ou ``"yoloe"``).
        variante: Identificador da variante (ex.: ``"yolo11s-seg"``).
        weights_pt: Arquivo de pesos pré-treinados iniciais (``.pt``).
        regime: ``"few_shot"`` ou ``"full_supervision"``.
        seed: Semente aleatória/de amostragem.
        k: Número K de exemplares few-shot (ou ``None``).
        fewshot_source: Representação de planta única.
        calibration_metric: Métrica de calibração em validação.
        device: String do dispositivo alvo.
        grupo: Letra do grupo (``"B"`` para YOLO, ``"C"`` para YOLOE).
        epochs_override: Sobrescrita opcional do número de épocas.
        patience_override: Sobrescrita opcional da paciência de early stopping.
        force: Força reexecução mesmo se o resumo em cache existir.
    Retorno:
        Caminho de ``resumo_execucao.json``.
    """
    sam_pipe.set_global_seed(seed)
    caminhos = config.get("caminhos", {})
    ckpt_root = sam_pipe.resolve_project_path(caminhos.get("checkpoints_dir", "checkpoints"))
    if family_key == "yoloe":
        m_cfg = config.get("modelos", {}).get("grupo_c_open_vocab_e_hibridos", {}).get("yoloe", {})
    else:
        m_cfg = config.get("modelos", {}).get("grupo_b_supervisionados", {}).get(family_key, {})

    exp_id = build_experiment_id(grupo=grupo, modelo=variante, regime=regime, seed=seed, k=k)
    done_path = _experiment_already_done(config, exp_id, force=force)
    if done_path is not None:
        return done_path
    threshold_grid = [float(x) for x in m_cfg.get("conf_grid", [0.15, 0.25, 0.35, 0.50])]
    default_thr = float(m_cfg.get("conf_padrao", 0.25))
    imgsz = int(m_cfg.get("imgsz", 1024))
    iou_nms = float(m_cfg.get("iou_nms", 0.60))
    retina = bool(m_cfg.get("retina_masks", True))

    _configure_ultralytics_root()
    import torch
    from ultralytics import YOLO, YOLOE  # type: ignore

    dataset_yaml = ensure_yolo_dataset_yaml(
        config, split_records, regime=regime, k=k, seed=seed, fewshot_source=fewshot_source
    )
    epochs = int(
        epochs_override
        if epochs_override is not None
        else (m_cfg.get("epochs_full", 100) if regime == "full_supervision" else m_cfg.get("epochs_fewshot", 80))
    )
    patience = int(
        patience_override
        if patience_override is not None
        else m_cfg.get("patience_early_stopping", 20)
    )
    batch_size = int(m_cfg.get("batch_size", 8))
    if device.startswith("cuda"):
        if family_key == "yoloe":
            batch_size = min(batch_size, 2)
        elif variante.endswith("m-seg"):
            batch_size = min(batch_size, 4)
        else:
            batch_size = min(batch_size, 6)
    if k is not None and k < batch_size:
        batch_size = max(1, k)

    model_cls = YOLOE if family_key == "yoloe" else YOLO
    model = model_cls(weights_pt)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    train_kwargs: Dict[str, Any] = {
        "data": str(dataset_yaml),
        "epochs": epochs,
        "patience": patience,
        "imgsz": imgsz,
        "batch": batch_size,
        "workers": 0 if os.name == "nt" else 4,
        "optimizer": str(m_cfg.get("optimizer", "AdamW")),
        "lr0": float(m_cfg.get("lr0", 0.001)),
        "weight_decay": float(m_cfg.get("weight_decay", 0.0005)),
        "seed": seed,
        "deterministic": True,
        "device": 0 if device.startswith("cuda") else "cpu",
        "project": str(ckpt_root),
        "name": exp_id,
        "exist_ok": True,
        "verbose": False,
    }
    if family_key == "yoloe":
        from ultralytics.models.yolo.yoloe import YOLOEPESegTrainer  # type: ignore

        train_kwargs["trainer"] = YOLOEPESegTrainer

    t0 = time.perf_counter()
    model.train(**train_kwargs)
    train_time_s = time.perf_counter() - t0
    del model
    _release_cuda_memory()
    best_pt = ckpt_root / exp_id / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = ckpt_root / exp_id / "weights" / "last.pt"
    eval_model = model_cls(str(best_pt))

    def infer_real(jpg_path: Path) -> Tuple[List[sam_pipe.Sam3Candidate], Optional[np.ndarray]]:
        im = cv2.imread(str(jpg_path), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"Erro ao ler '{jpg_path}'.")
        h, w = im.shape[:2]
        try:
            res = eval_model.predict(
                source=im,
                conf=sam_pipe.RAW_INSTANCE_SCORE_FLOOR,
                iou=iou_nms,
                imgsz=imgsz,
                max_det=60,
                retina_masks=retina,
                device=0 if device.startswith("cuda") else "cpu",
                verbose=False,
            )[0]
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            _release_cuda_memory()
            res = eval_model.predict(
                source=im,
                conf=sam_pipe.RAW_INSTANCE_SCORE_FLOOR,
                iou=iou_nms,
                imgsz=imgsz,
                max_det=60,
                retina_masks=False,
                device=0 if device.startswith("cuda") else "cpu",
                verbose=False,
            )[0]
        return _ultralytics_result_to_candidates(res, h, w), None

    # [EN] Compute SHA-256 digest for checkpoint provenance and integrity audit | [PT-BR] Calcula hash SHA-256 para proveniência e auditoria de integridade do checkpoint
    ckpt_info = {
        "weights_iniciais": weights_pt,
        "checkpoint_treinado": sam_pipe.format_portable_path(best_pt),
        "checkpoint_sha256": sam_pipe.compute_file_sha256_cached(best_pt),
        "dataset_yaml": sam_pipe.format_portable_path(dataset_yaml),
    }
    res_path = finalize_baseline_experiment(
        config=config,
        split_records=split_records,
        morph_params=morph_params,
        exp_id=exp_id,
        grupo=grupo,
        modelo=variante,
        variante=variante,
        repo_or_ckpt=sam_pipe.format_portable_path(best_pt),
        regime=regime,
        seed=seed,
        k=k,
        prompt_text=None,
        threshold_grid=threshold_grid,
        default_threshold=default_thr,
        calibration_metric=calibration_metric,
        infer_fn=infer_real,
        train_time_s=train_time_s,
        checkpoint_info=ckpt_info,
        device=device,
    )
    del eval_model
    _release_cuda_memory()
    return res_path


# ==============================================================================
# [EN] Group B: Mask R-CNN ResNet-50-FPN (TorchVision)
# [PT-BR] Grupo B: Mask R-CNN ResNet-50-FPN (TorchVision)
# ==============================================================================

def _build_labelme_instance_sample(
    rec: dict, max_side: int = 1333, flip_h: bool = False
) -> Tuple[Any, Dict[str, Any]]:
    """
    [EN] Loads a LabelMe image/polygon record into a scaled RGB tensor and TorchVision
    detection target dictionary (``boxes``, ``labels``, ``masks``) for Mask R-CNN training.
    Args:
        rec: Image metadata record containing ``jpg_path`` and ``json_path``.
        max_side: Maximum longer-edge length in pixels (default: ``1333``).
        flip_h: Apply random horizontal flip augmentation.
    Returns:
        Tuple ``(image_tensor_chw, target_dict)``.

    [PT-BR] Carrega par (tensor RGB, target dict) a partir de anotação LabelMe para treino
    de Mask R-CNN.
    Parâmetros:
        rec: Registro de metadados contendo ``jpg_path`` e ``json_path``.
        max_side: Comprimento máximo do lado maior em pixels (padrão: ``1333``).
        flip_h: Aplica espelhamento horizontal para aumento de dados.
    Retorno:
        Tupla ``(image_tensor_chw, target_dict)``.
    """
    import torch

    bgr = cv2.imread(str(rec["jpg_path"]), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Erro ao ler '{rec['jpg_path']}'.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h0, w0 = rgb.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h0, w0)))
    nw = max(32, int(round(w0 * scale)))
    nh = max(32, int(round(h0 * scale)))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)

    ann = cf.load_labelme_json(rec["json_path"])
    polys = cf.extract_polygons(ann, width=w0, height=h0, target_label="sunpatiens")

    masks_list: List[np.ndarray] = []
    boxes_list: List[List[float]] = []
    for pts in polys:
        scaled_pts = pts * scale
        if flip_h:
            scaled_pts[:, 0] = (nw - 1.0) - scaled_pts[:, 0]
        m = np.zeros((nh, nw), dtype=np.uint8)
        cv2.fillPoly(m, [np.round(scaled_pts).astype(np.int32)], 1)
        ys, xs = np.where(m > 0)
        if len(xs) == 0:
            continue
        x1, x2 = float(np.min(xs)), float(np.max(xs))
        y1, y2 = float(np.min(ys)), float(np.max(ys))
        if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
            continue
        masks_list.append(m)
        boxes_list.append([x1, y1, x2, y2])

    if flip_h:
        rgb = np.ascontiguousarray(rgb[:, ::-1, :])

    img_t = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
    if not boxes_list:
        target = {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "masks": torch.zeros((0, nh, nw), dtype=torch.uint8),
        }
    else:
        target = {
            "boxes": torch.as_tensor(boxes_list, dtype=torch.float32),
            "labels": torch.ones((len(boxes_list),), dtype=torch.int64),
            "masks": torch.as_tensor(np.stack(masks_list, axis=0), dtype=torch.uint8),
        }
    return img_t, target


def _build_mask_rcnn_model(min_size: int, max_size: int) -> Any:
    """
    [EN] Instantiates a COCO-pretrained Mask R-CNN ResNet-50-FPN model with both box and
    mask heads replaced for binary segmentation (background + ``sunpatiens``).
    Args:
        min_size: Minimum image side for GeneralizedRCNNTransform.
        max_size: Maximum image side for GeneralizedRCNNTransform.
    Returns:
        Configured ``torchvision`` Mask R-CNN ``nn.Module``.

    [PT-BR] Instancia Mask R-CNN ResNet-50-FPN pré-treinado em COCO adaptado para 1 classe + fundo.
    Parâmetros:
        min_size: Tamanho mínimo do lado da imagem no GeneralizedRCNNTransform.
        max_size: Tamanho máximo do lado da imagem no GeneralizedRCNNTransform.
    Retorno:
        Módulo ``nn.Module`` Mask R-CNN configurado.
    """
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import (
        MaskRCNNPredictor,
        MaskRCNN_ResNet50_FPN_Weights,
    )

    model = torchvision.models.detection.maskrcnn_resnet50_fpn(
        weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1,
        min_size=min_size,
        max_size=max_size,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, 2)
    return model


def run_mask_rcnn_experiment(
    config: dict,
    split_records: Dict[str, List[dict]],
    morph_params: mve.ParametrosMorfologia,
    regime: str,
    seed: int,
    k: Optional[int],
    fewshot_source: str,
    calibration_metric: str,
    device: str,
    epochs_override: Optional[int] = None,
    patience_override: Optional[int] = None,
    force: bool = False,
) -> Path:
    """
    [EN] Trains and evaluates Mask R-CNN ResNet-50-FPN (``COCO_V1``) using SGD + CosineAnnealingLR
    with early stopping strictly tracking pixel-level F1 on ``val_calibracao``.
    Args:
        config: Loaded experiment YAML dictionary.
        split_records: Dataset split dictionary.
        morph_params: Shared morphological filtering parameters.
        regime: ``"few_shot"`` or ``"full_supervision"``.
        seed: Random/sampling seed.
        k: Support size K for few-shot runs (or ``None``).
        fewshot_source: Single-plant asset representation.
        calibration_metric: Validation threshold calibration objective.
        device: Target execution device.
        epochs_override: Optional epoch override.
        patience_override: Optional early-stopping patience override.
        force: Force re-execution if already cached.
    Returns:
        Path to ``resumo_execucao.json``.

    [PT-BR] Treina e avalia Mask R-CNN ResNet-50-FPN (``COCO_V1``) com SGD + CosineAnnealingLR
    e early stopping monitorando F1 em nível de pixel estritamente em ``val_calibracao``.
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
        split_records: Dicionário de splits do dataset.
        morph_params: Parâmetros morfológicos compartilhados.
        regime: ``"few_shot"`` ou ``"full_supervision"``.
        seed: Semente aleatória/de amostragem.
        k: Número K de exemplares few-shot (ou ``None``).
        fewshot_source: Representação de planta única.
        calibration_metric: Critério de calibração em validação.
        device: Dispositivo de execução alvo.
        epochs_override: Sobrescrita opcional de épocas.
        patience_override: Sobrescrita opcional de paciência do early stopping.
        force: Força reexecução se já existir cache.
    Retorno:
        Caminho de ``resumo_execucao.json``.
    """
    sam_pipe.set_global_seed(seed)
    caminhos = config.get("caminhos", {})
    ckpt_root = sam_pipe.resolve_project_path(caminhos.get("checkpoints_dir", "checkpoints"))
    m_cfg = config.get("modelos", {}).get("grupo_b_supervisionados", {}).get("mask_rcnn", {})

    modelo_nome = str(m_cfg.get("nome", "mask_rcnn_r50_fpn"))
    exp_id = build_experiment_id(grupo="B", modelo=modelo_nome, regime=regime, seed=seed, k=k)
    done_path = _experiment_already_done(config, exp_id, force=force)
    if done_path is not None:
        return done_path
    threshold_grid = [float(x) for x in m_cfg.get("score_thresh_grid", [0.20, 0.30, 0.40, 0.50, 0.60])]
    default_thr = float(m_cfg.get("score_thresh_padrao", 0.50))
    mask_thresh = float(m_cfg.get("mask_thresh", 0.50))

    import torch

    train_recs, val_recs = get_train_and_val_records(
        config, split_records, regime=regime, k=k, seed=seed, fewshot_source=fewshot_source
    )
    min_size = int(m_cfg.get("min_size", 800))
    max_size = int(m_cfg.get("max_size", 1333))
    epochs = int(
        epochs_override
        if epochs_override is not None
        else (m_cfg.get("epochs_full", 50) if regime == "full_supervision" else m_cfg.get("epochs_fewshot", 40))
    )
    patience = int(
        patience_override
        if patience_override is not None
        else m_cfg.get("patience_early_stopping", 10)
    )
    batch_size = max(1, min(int(m_cfg.get("batch_size", 4)), 2 if device.startswith("cuda") else 4, len(train_recs)))

    model = _build_mask_rcnn_model(min_size=min_size, max_size=max_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=float(m_cfg.get("lr", 0.005)),
        momentum=float(m_cfg.get("momentum", 0.9)),
        weight_decay=float(m_cfg.get("weight_decay", 0.0001)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    val_gold = {
        r["image_id"]: sam_pipe.rasterize_gold_crop_mask(r["json_path"], r["height"], r["width"])
        for r in val_recs
    }
    best_ckpt = ckpt_root / exp_id / "best.pt"
    best_ckpt.parent.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    no_improve = 0

    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        order = list(range(len(train_recs)))
        np.random.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch_ids = order[start : start + batch_size]
            imgs_b, tgts_b = [], []
            for idx in batch_ids:
                flip_h = bool(np.random.rand() < 0.5)
                img_t, tgt = _build_labelme_instance_sample(
                    train_recs[idx], max_side=max_size, flip_h=flip_h
                )
                if len(tgt["boxes"]) == 0:
                    continue
                imgs_b.append(img_t.to(device))
                tgts_b.append({kk: vv.to(device) for kk, vv in tgt.items()})
            if not imgs_b:
                continue
            optimizer.zero_grad()
            loss_dict = model(imgs_b, tgts_b)
            loss = sum(loss_dict.values())
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        f1s: List[float] = []
        with torch.inference_mode():
            for rec in val_recs:
                img_t, _ = _build_labelme_instance_sample(rec, max_side=max_size, flip_h=False)
                out = model([img_t.to(device)])[0]
                scores_np = out["scores"].detach().cpu().numpy()
                masks_np = out["masks"].detach().cpu().numpy()
                keep = scores_np >= default_thr
                pred = np.zeros((rec["height"], rec["width"]), dtype=bool)
                if np.any(keep):
                    for m_soft in masks_np[keep, 0]:
                        m_bin = m_soft >= mask_thresh
                        if m_bin.shape != (rec["height"], rec["width"]):
                            m_bin = (
                                cv2.resize(
                                    m_bin.astype(np.uint8),
                                    (rec["width"], rec["height"]),
                                    interpolation=cv2.INTER_NEAREST,
                                )
                                > 0
                            )
                        pred |= m_bin
                f1s.append(sam_pipe._compute_binary_pixel_metrics(pred, val_gold[rec["image_id"]])["f1"])

        # [EN] Early stopping checkpointing strictly on val_calibracao F1 | [PT-BR] Checkpoint e early stopping estritamente pelo F1 em val_calibracao
        mean_f1 = float(np.mean(f1s)) if f1s else 0.0
        if mean_f1 > best_val_f1 + 1e-5:
            best_val_f1 = mean_f1
            no_improve = 0
            torch.save(model.state_dict(), str(best_ckpt))
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_time_s = time.perf_counter() - t0
    if best_ckpt.is_file():
        model.load_state_dict(torch.load(str(best_ckpt), map_location=device))
    model.eval()

    def infer_real(jpg_path: Path) -> Tuple[List[sam_pipe.Sam3Candidate], Optional[np.ndarray]]:
        bgr = cv2.imread(str(jpg_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Erro ao ler '{jpg_path}'.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        img_t = torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(device) / 255.0
        with torch.inference_mode():
            out = model([img_t])[0]
        scores_np = out["scores"].detach().cpu().numpy()
        boxes_np = out["boxes"].detach().cpu().numpy()
        masks_np = out["masks"].detach().cpu().numpy()
        cands: List[sam_pipe.Sam3Candidate] = []
        for idx, sc in enumerate(scores_np):
            if float(sc) < sam_pipe.RAW_INSTANCE_SCORE_FLOOR:
                continue
            m = masks_np[idx, 0] >= mask_thresh
            if m.shape[:2] != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if not np.any(m):
                continue
            bx = boxes_np[idx]
            cands.append(
                sam_pipe.Sam3Candidate(
                    mask=m,
                    score=float(sc),
                    box_xyxy=(float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])),
                )
            )
        return cands, None

    ckpt_info = {
        "weights_iniciais": "MaskRCNN_ResNet50_FPN_Weights.COCO_V1",
        "checkpoint_treinado": sam_pipe.format_portable_path(best_ckpt),
        "checkpoint_sha256": sam_pipe.compute_file_sha256_cached(best_ckpt),
        "best_val_f1": round(best_val_f1, 6),
    }
    res_path = finalize_baseline_experiment(
        config=config,
        split_records=split_records,
        morph_params=morph_params,
        exp_id=exp_id,
        grupo="B",
        modelo=modelo_nome,
        variante="resnet50_fpn",
        repo_or_ckpt=sam_pipe.format_portable_path(best_ckpt),
        regime=regime,
        seed=seed,
        k=k,
        prompt_text=None,
        threshold_grid=threshold_grid,
        default_threshold=default_thr,
        calibration_metric=calibration_metric,
        infer_fn=infer_real,
        train_time_s=train_time_s,
        checkpoint_info=ckpt_info,
        device=device,
    )
    del model
    _release_cuda_memory()
    return res_path


# ==============================================================================
# [EN] Group B: U-Net ResNet-34 (segmentation_models_pytorch / torchvision fallback)
# [PT-BR] Grupo B: U-Net ResNet-34 (segmentation_models_pytorch / fallback torchvision)
# ==============================================================================

def _prepare_unet_tensor(
    rgb: np.ndarray, input_hw: Tuple[int, int]
) -> Any:
    """
    [EN] Resizes an RGB image and applies ImageNet mean/std normalization for U-Net input.
    Args:
        rgb: Input RGB array ``(H, W, 3)``.
        input_hw: Target spatial size ``(height, width)``.
    Returns:
        Normalized ``torch.FloatTensor`` of shape ``(3, H, W)``.

    [PT-BR] Normaliza imagem RGB redimensionada para entrada ImageNet ``(3, H, W)`` da U-Net.
    Parâmetros:
        rgb: Array RGB de entrada ``(H, W, 3)``.
        input_hw: Dimensão espacial alvo ``(altura, largura)``.
    Retorno:
        ``torch.FloatTensor`` normalizado de forma ``(3, H, W)``.
    """
    import torch

    th, tw = input_hw
    resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (resized - mean) / std
    return torch.from_numpy(norm.transpose(2, 0, 1)).float()


def _build_resnet34_unet_model(
    encoder_name: str = "resnet34",
    encoder_weights: str = "imagenet",
) -> Tuple[Any, str]:
    """
    [EN] Instantiates a ResNet-34 U-Net via ``segmentation_models_pytorch`` when available,
    or falls back transparently to a pure ``torchvision`` encoder-decoder implementation.
    Args:
        encoder_name: Backbone encoder name (default: ``"resnet34"``).
        encoder_weights: Pretrained weights tag (default: ``"imagenet"``).
    Returns:
        Tuple ``(unet_module, architecture_label)``.

    [PT-BR] Instancia U-Net via ``segmentation_models_pytorch`` ou fallback nativo ``torchvision``.
    Parâmetros:
        encoder_name: Nome do encoder backbone (padrão: ``"resnet34"``).
        encoder_weights: Identificador dos pesos pré-treinados (padrão: ``"imagenet"``).
    Retorno:
        Tupla ``(modulo_unet, rotulo_arquitetura)``.
    """
    try:
        import segmentation_models_pytorch as smp  # type: ignore

        model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
        )
        return model, "smp.Unet"
    except ImportError:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torchvision.models import ResNet34_Weights, resnet34  # type: ignore

        class _DecoderBlock(nn.Module):
            def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
                super().__init__()
                self.block = nn.Sequential(
                    nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                )

            def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
                if skip is not None:
                    x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                    x = torch.cat([x, skip], dim=1)
                else:
                    x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
                return self.block(x)

        class _ResNet34UNet(nn.Module):
            def __init__(self, pretrained: bool = True) -> None:
                super().__init__()
                weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
                enc = resnet34(weights=weights)
                self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)
                self.pool = enc.maxpool
                self.enc1 = enc.layer1
                self.enc2 = enc.layer2
                self.enc3 = enc.layer3
                self.enc4 = enc.layer4
                self.dec4 = _DecoderBlock(512, 256, 256)
                self.dec3 = _DecoderBlock(256, 128, 128)
                self.dec2 = _DecoderBlock(128, 64, 64)
                self.dec1 = _DecoderBlock(64, 64, 32)
                self.head = nn.Sequential(
                    nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(16),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(16, 1, kernel_size=1),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h, w = x.shape[-2:]
                s0 = self.stem(x)
                s1 = self.enc1(self.pool(s0))
                s2 = self.enc2(s1)
                s3 = self.enc3(s2)
                b = self.enc4(s3)
                d4 = self.dec4(b, s3)
                d3 = self.dec3(d4, s2)
                d2 = self.dec2(d3, s1)
                d1 = self.dec1(d2, s0)
                up = F.interpolate(d1, size=(h, w), mode="bilinear", align_corners=False)
                return self.head(up)

        use_pretrained = str(encoder_weights).lower() != "none"
        return _ResNet34UNet(pretrained=use_pretrained), "torchvision_resnet34_unet"


def run_unet_experiment(
    config: dict,
    split_records: Dict[str, List[dict]],
    morph_params: mve.ParametrosMorfologia,
    regime: str,
    seed: int,
    k: Optional[int],
    fewshot_source: str,
    calibration_metric: str,
    device: str,
    epochs_override: Optional[int] = None,
    patience_override: Optional[int] = None,
    force: bool = False,
) -> Path:
    """
    [EN] Trains and evaluates U-Net ResNet-34 with hybrid ``0.5 * BCEWithLogits + 0.5 * Dice``
    loss, AdamW + CosineAnnealingLR, early stopping on ``val_calibracao``, and continuous
    probability-map export (``_prob.png``).
    Args:
        config: Loaded experiment YAML dictionary.
        split_records: Dataset split dictionary.
        morph_params: Shared morphological filtering parameters.
        regime: ``"few_shot"`` or ``"full_supervision"``.
        seed: Random/sampling seed.
        k: Support size K for few-shot runs (or ``None``).
        fewshot_source: Single-plant asset representation.
        calibration_metric: Validation threshold calibration objective.
        device: Target execution device.
        epochs_override: Optional epoch override.
        patience_override: Optional early-stopping patience override.
        force: Force re-execution if already cached.
    Returns:
        Path to ``resumo_execucao.json``.

    [PT-BR] Treina e avalia U-Net ResNet-34 com perda híbrida ``0.5 * BCEWithLogits + 0.5 * Dice``,
    AdamW + CosineAnnealingLR, early stopping em ``val_calibracao`` e exportação de mapas
    contínuos de probabilidade (``_prob.png``).
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
        split_records: Dicionário de splits do dataset.
        morph_params: Parâmetros morfológicos compartilhados.
        regime: ``"few_shot"`` ou ``"full_supervision"``.
        seed: Semente aleatória/de amostragem.
        k: Número K de exemplares few-shot (ou ``None``).
        fewshot_source: Representação de planta única.
        calibration_metric: Critério de calibração em validação.
        device: Dispositivo de execução alvo.
        epochs_override: Sobrescrita opcional de épocas.
        patience_override: Sobrescrita opcional de paciência do early stopping.
        force: Força reexecução se já existir cache.
    Retorno:
        Caminho de ``resumo_execucao.json``.
    """
    sam_pipe.set_global_seed(seed)
    caminhos = config.get("caminhos", {})
    ckpt_root = sam_pipe.resolve_project_path(caminhos.get("checkpoints_dir", "checkpoints"))
    m_cfg = config.get("modelos", {}).get("grupo_b_supervisionados", {}).get("unet", {})

    modelo_nome = str(m_cfg.get("nome", "unet_resnet34"))
    exp_id = build_experiment_id(grupo="B", modelo=modelo_nome, regime=regime, seed=seed, k=k)
    done_path = _experiment_already_done(config, exp_id, force=force)
    if done_path is not None:
        return done_path
    threshold_grid = [float(x) for x in m_cfg.get("prob_thresh_grid", [0.30, 0.40, 0.50, 0.60, 0.70])]
    default_thr = float(m_cfg.get("prob_thresh_padrao", 0.50))

    import torch
    import torch.nn as nn

    train_recs, val_recs = get_train_and_val_records(
        config, split_records, regime=regime, k=k, seed=seed, fewshot_source=fewshot_source
    )
    in_sz = m_cfg.get("input_size", [1024, 1024])
    in_h, in_w = int(in_sz[0]), int(in_sz[1])
    epochs = int(
        epochs_override
        if epochs_override is not None
        else (m_cfg.get("epochs_full", 80) if regime == "full_supervision" else m_cfg.get("epochs_fewshot", 60))
    )
    patience = int(
        patience_override
        if patience_override is not None
        else m_cfg.get("patience_early_stopping", 15)
    )
    batch_size = max(1, min(int(m_cfg.get("batch_size", 4)), len(train_recs)))

    model, unet_arch_name = _build_resnet34_unet_model(
        encoder_name=str(m_cfg.get("encoder", "resnet34")),
        encoder_weights=str(m_cfg.get("encoder_weights", "imagenet")),
    )
    model = model.to(device)
    bce_loss = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(m_cfg.get("lr", 0.0003)),
        weight_decay=float(m_cfg.get("weight_decay", 0.0001)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    def _dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        inter = torch.sum(probs * targets, dim=(1, 2, 3))
        union = torch.sum(probs, dim=(1, 2, 3)) + torch.sum(targets, dim=(1, 2, 3))
        return 1.0 - torch.mean((2.0 * inter + 1e-6) / (union + 1e-6))

    best_ckpt = ckpt_root / exp_id / "best.pt"
    best_ckpt.parent.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    no_improve = 0

    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        order = list(range(len(train_recs)))
        np.random.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch_ids = order[start : start + batch_size]
            xs, ys = [], []
            for idx in batch_ids:
                rec = train_recs[idx]
                bgr = cv2.imread(str(rec["jpg_path"]), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mask = sam_pipe.rasterize_gold_crop_mask(
                    rec["json_path"], rec["height"], rec["width"]
                ).astype(np.float32)
                if np.random.rand() < 0.5:
                    rgb = rgb[:, ::-1, :].copy()
                    mask = mask[:, ::-1].copy()
                if np.random.rand() < 0.5:
                    rgb = rgb[::-1, :, :].copy()
                    mask = mask[::-1, :].copy()
                xs.append(_prepare_unet_tensor(rgb, (in_h, in_w)))
                m_res = cv2.resize(mask, (in_w, in_h), interpolation=cv2.INTER_NEAREST)
                ys.append(torch.from_numpy(m_res[None, :, :]).float())
            if not xs:
                continue
            xb = torch.stack(xs, dim=0).to(device)
            yb = torch.stack(ys, dim=0).to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = 0.5 * bce_loss(logits, yb) + 0.5 * _dice_loss(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        f1s: List[float] = []
        with torch.inference_mode():
            for rec in val_recs:
                bgr = cv2.imread(str(rec["jpg_path"]), cv2.IMREAD_COLOR)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                xb = _prepare_unet_tensor(rgb, (in_h, in_w)).unsqueeze(0).to(device)
                prob = torch.sigmoid(model(xb))[0, 0].detach().cpu().numpy()
                prob_orig = cv2.resize(
                    prob, (rec["width"], rec["height"]), interpolation=cv2.INTER_LINEAR
                )
                gold = sam_pipe.rasterize_gold_crop_mask(
                    rec["json_path"], rec["height"], rec["width"]
                )
                f1s.append(sam_pipe._compute_binary_pixel_metrics(prob_orig >= default_thr, gold)["f1"])
        # [EN] Early stopping checkpointing strictly on val_calibracao F1 | [PT-BR] Checkpoint e early stopping estritamente pelo F1 em val_calibracao
        mean_f1 = float(np.mean(f1s)) if f1s else 0.0
        if mean_f1 > best_val_f1 + 1e-5:
            best_val_f1 = mean_f1
            no_improve = 0
            torch.save(model.state_dict(), str(best_ckpt))
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_time_s = time.perf_counter() - t0
    if best_ckpt.is_file():
        model.load_state_dict(torch.load(str(best_ckpt), map_location=device))
    model.eval()

    def infer_real(jpg_path: Path) -> Tuple[List[sam_pipe.Sam3Candidate], Optional[np.ndarray]]:
        bgr = cv2.imread(str(jpg_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Erro ao ler '{jpg_path}'.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        xb = _prepare_unet_tensor(rgb, (in_h, in_w)).unsqueeze(0).to(device)
        with torch.inference_mode():
            prob = torch.sigmoid(model(xb))[0, 0].detach().cpu().numpy()
        prob_orig = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        cands = _extract_prob_components_as_candidates(prob_orig, default_thr)
        return cands, prob_orig

    ckpt_info = {
        "arquitetura": unet_arch_name,
        "encoder": str(m_cfg.get("encoder", "resnet34")),
        "encoder_weights": str(m_cfg.get("encoder_weights", "imagenet")),
        "checkpoint_treinado": sam_pipe.format_portable_path(best_ckpt),
        "checkpoint_sha256": sam_pipe.compute_file_sha256_cached(best_ckpt),
        "best_val_f1": round(best_val_f1, 6),
    }
    res_path = finalize_baseline_experiment(
        config=config,
        split_records=split_records,
        morph_params=morph_params,
        exp_id=exp_id,
        grupo="B",
        modelo=modelo_nome,
        variante="resnet34",
        repo_or_ckpt=sam_pipe.format_portable_path(best_ckpt),
        regime=regime,
        seed=seed,
        k=k,
        prompt_text=None,
        threshold_grid=threshold_grid,
        default_threshold=default_thr,
        calibration_metric=calibration_metric,
        infer_fn=infer_real,
        train_time_s=train_time_s,
        checkpoint_info=ckpt_info,
        device=device,
        is_semantic_prob_model=True,
    )
    del model
    _release_cuda_memory()
    return res_path


# ==============================================================================
# [EN] Group C: Grounding DINO + SAM (Zero-Shot Open-Vocabulary)
# [PT-BR] Grupo C: Grounding DINO + SAM (Open-Vocabulary Zero-Shot)
# ==============================================================================

_GD_SAM_CACHE: Dict[Tuple[str, str, str], Tuple[Any, Any, Any, Any]] = {}
_HYBRID_REFINER_CACHE: Dict[Tuple[str, bool, bool], Tuple[Any, Dict[str, Any]]] = {}


def run_grounding_dino_sam_experiment(
    config: dict,
    split_records: Dict[str, List[dict]],
    morph_params: mve.ParametrosMorfologia,
    prompt_text: str,
    prompt_idx: int,
    seed: int,
    calibration_metric: str,
    device: str,
    force: bool = False,
) -> Path:
    """
    [EN] Executes the two-stage zero-shot open-vocabulary pipeline: Grounding DINO box
    detection (text-prompted) followed by SAM ViT-H mask segmentation (batched 12 boxes/pass).
    Args:
        config: Loaded experiment YAML dictionary.
        split_records: Dataset split dictionary.
        morph_params: Shared morphological filtering parameters.
        prompt_text: English concept prompt (period appended automatically for Grounding DINO).
        prompt_idx: 1-based prompt index for experiment ID formatting.
        seed: Random seed.
        calibration_metric: Validation threshold calibration objective.
        device: Target execution device.
        force: Force re-execution if already cached.
    Returns:
        Path to ``resumo_execucao.json``.

    [PT-BR] Executa pipeline zero-shot open-vocabulary em dois estágios: detecção de caixas
    via Grounding DINO (prompt textual) seguida de segmentação SAM ViT-H (12 caixas/lote).
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
        split_records: Dicionário de splits do dataset.
        morph_params: Parâmetros morfológicos compartilhados.
        prompt_text: Prompt conceitual em inglês (ponto final adicionado para o Grounding DINO).
        prompt_idx: Índice 1-based do prompt para compor o ID.
        seed: Semente aleatória.
        calibration_metric: Critério de calibração em validação.
        device: Dispositivo de execução alvo.
        force: Força reexecução se já existir cache.
    Retorno:
        Caminho de ``resumo_execucao.json``.
    """
    sam_pipe.set_global_seed(seed)
    gd_cfg = config.get("modelos", {}).get("grupo_c_open_vocab_e_hibridos", {}).get("grounding_dino_sam", {})
    gd_repo = str(gd_cfg.get("grounding_dino_repo_id", "IDEA-Research/grounding-dino-base"))
    sam_repo = str(gd_cfg.get("sam_repo_id", "facebook/sam-vit-huge"))
    threshold_grid = [float(x) for x in gd_cfg.get("box_threshold_grid", [0.20, 0.25, 0.30, 0.35, 0.40])]
    default_thr = float(gd_cfg.get("box_threshold_padrao", 0.30))
    text_thr = float(gd_cfg.get("text_threshold", 0.25))

    exp_id = build_experiment_id(
        grupo="C",
        modelo="grounding_dino_sam",
        regime="zero_shot_texto",
        seed=seed,
        prompt_idx=prompt_idx,
    )
    done_path = _experiment_already_done(config, exp_id, force=force)
    if done_path is not None:
        return done_path

    import torch
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        SamModel,
        SamProcessor,
    )

    cache_key = (gd_repo, sam_repo, device)
    if cache_key in _GD_SAM_CACHE:
        gd_proc, gd_model, sam_proc, sam_model = _GD_SAM_CACHE[cache_key]
    else:
        hf_token = sam_pipe.get_hf_token(config)
        gd_proc = AutoProcessor.from_pretrained(gd_repo, token=hf_token)
        gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_repo, token=hf_token).to(device)
        gd_model.eval()

        sam_proc = SamProcessor.from_pretrained(sam_repo, token=hf_token)
        sam_model = SamModel.from_pretrained(sam_repo, token=hf_token).to(device)
        sam_model.eval()
        _GD_SAM_CACHE[cache_key] = (gd_proc, gd_model, sam_proc, sam_model)

    gd_query = f"{prompt_text.strip().rstrip('.')}."

    def infer_real(jpg_path: Path) -> Tuple[List[sam_pipe.Sam3Candidate], Optional[np.ndarray]]:
        pil_img = Image.open(jpg_path).convert("RGB")
        w, h = pil_img.size
        inputs = gd_proc(images=pil_img, text=gd_query, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = gd_model(**inputs)

        target_sizes = torch.tensor([[h, w]], device=device)
        try:
            det = gd_proc.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=sam_pipe.RAW_INSTANCE_SCORE_FLOOR,
                text_threshold=text_thr,
                target_sizes=target_sizes,
            )[0]
        except TypeError:
            det = gd_proc.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=sam_pipe.RAW_INSTANCE_SCORE_FLOOR,
                text_threshold=text_thr,
                target_sizes=target_sizes,
            )[0]

        boxes_np = det["boxes"].detach().cpu().numpy()
        scores_np = det["scores"].detach().cpu().numpy()
        if len(boxes_np) == 0:
            return [], None

        cands: List[sam_pipe.Sam3Candidate] = []
        chunk_sz = 12
        for start in range(0, len(boxes_np), chunk_sz):
            sub_boxes = boxes_np[start : start + chunk_sz].tolist()
            sub_scores = scores_np[start : start + chunk_sz]
            sam_inputs = sam_proc(
                images=pil_img, input_boxes=[sub_boxes], return_tensors="pt"
            ).to(device)
            with torch.inference_mode():
                sam_out = sam_model(**sam_inputs)
            post_masks = sam_proc.image_processor.post_process_masks(
                sam_out.pred_masks.detach().cpu(),
                sam_inputs["original_sizes"].detach().cpu(),
                sam_inputs["reshaped_input_sizes"].detach().cpu(),
            )[0]
            iou_scores = sam_out.iou_scores[0].detach().cpu().numpy()
            for bi, sc in enumerate(sub_scores):
                best_m_idx = int(np.argmax(iou_scores[bi]))
                m = post_masks[bi, best_m_idx].numpy() > 0.0
                if not np.any(m):
                    continue
                bx = sub_boxes[bi]
                cands.append(
                    sam_pipe.Sam3Candidate(
                        mask=m,
                        score=float(sc),
                        box_xyxy=(float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])),
                    )
                )
        return cands, None

    ckpt_info = {"grounding_dino_repo_id": gd_repo, "sam_repo_id": sam_repo}
    return finalize_baseline_experiment(
        config=config,
        split_records=split_records,
        morph_params=morph_params,
        exp_id=exp_id,
        grupo="C",
        modelo="grounding_dino_sam",
        variante=f"{gd_repo}+{sam_repo}",
        repo_or_ckpt=gd_repo,
        regime="zero_shot_texto",
        seed=seed,
        k=None,
        prompt_text=prompt_text,
        threshold_grid=threshold_grid,
        default_threshold=default_thr,
        calibration_metric=calibration_metric,
        infer_fn=infer_real,
        train_time_s=0.0,
        checkpoint_info=ckpt_info,
        device=device,
    )


# ==============================================================================
# [EN] Group C: YOLOE (Zero-Shot Text, Few-Shot Visual Prompt, Full-Supervision)
# [PT-BR] Grupo C: YOLOE (Zero-Shot Texto, Few-Shot Visual Prompt, Full-Supervision)
# ==============================================================================

def run_yoloe_open_or_fewshot_experiment(
    config: dict,
    split_records: Dict[str, List[dict]],
    morph_params: mve.ParametrosMorfologia,
    regime: str,
    seed: int,
    k: Optional[int],
    prompt_text: Optional[str],
    prompt_idx: Optional[int],
    calibration_metric: str,
    device: str,
    force: bool = False,
) -> Path:
    """
    [EN] Evaluates YOLOE (``yoloe-11s-seg``) in zero-shot text-prompting or few-shot visual
    prompting regimes. In few-shot mode, extracts Visual Prompt Embeddings (VPE) from the K
    single-plant exemplars, averages and L2-normalizes them as the class prototype.
    Args:
        config: Loaded experiment YAML dictionary.
        split_records: Dataset split dictionary.
        morph_params: Shared morphological filtering parameters.
        regime: ``"zero_shot_texto"`` or ``"few_shot_exemplar"``.
        seed: Random/sampling seed.
        k: Support size K for few-shot exemplar regime.
        prompt_text: English text prompt for zero-shot text regime.
        prompt_idx: 1-based prompt index.
        calibration_metric: Validation threshold calibration objective.
        device: Target execution device.
        force: Force re-execution if already cached.
    Returns:
        Path to ``resumo_execucao.json``.

    [PT-BR] Executa YOLOE (``yoloe-11s-seg``) nos regimes ``zero_shot_texto`` ou
    ``few_shot_exemplar`` (visual prompt). No modo few-shot, extrai Visual Prompt Embeddings
    (VPE) dos K exemplares de planta única, calcula a média e normaliza em L2.
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
        split_records: Dicionário de splits do dataset.
        morph_params: Parâmetros morfológicos compartilhados.
        regime: ``"zero_shot_texto"`` ou ``"few_shot_exemplar"``.
        seed: Semente aleatória/de amostragem.
        k: Número K de exemplares para few-shot.
        prompt_text: Prompt textual em inglês para zero-shot.
        prompt_idx: Índice 1-based do prompt.
        calibration_metric: Critério de calibração em validação.
        device: Dispositivo de execução alvo.
        force: Força reexecução se já existir cache.
    Retorno:
        Caminho de ``resumo_execucao.json``.
    """
    sam_pipe.set_global_seed(seed)
    ye_cfg = config.get("modelos", {}).get("grupo_c_open_vocab_e_hibridos", {}).get("yoloe", {})
    variante = str(ye_cfg.get("variante", "yoloe-11s-seg"))
    weights_pt = str(ye_cfg.get("pesos_iniciais", "yoloe-11s-seg.pt"))
    imgsz = int(ye_cfg.get("imgsz", 1024))
    threshold_grid = [float(x) for x in ye_cfg.get("conf_grid", [0.15, 0.20, 0.25, 0.30, 0.40, 0.50])]
    default_thr = float(ye_cfg.get("conf_padrao", 0.25))

    exp_id = build_experiment_id(
        grupo="C",
        modelo=variante,
        regime=regime,
        seed=seed,
        k=k,
        prompt_idx=prompt_idx,
    )
    done_path = _experiment_already_done(config, exp_id, force=force)
    if done_path is not None:
        return done_path

    import torch
    import torch.nn.functional as F
    from ultralytics import YOLOE  # type: ignore

    model = YOLOE(weights_pt)
    if regime == "zero_shot_texto":
        assert prompt_text is not None
        names = [prompt_text]
        model.set_classes(names, model.get_text_pe(names))
    elif regime == "few_shot_exemplar":
        assert k is not None
        try:
            from ultralytics.models.yolo.yoloe.predict import YOLOEVPSegPredictor  # type: ignore
        except ImportError:
            from ultralytics.models.yolo.yoloe.predict_vp import YOLOEVPSegPredictor  # type: ignore

        support_assets = sam_pipe.ensure_fewshot_seed_assets(config, split_records, k=k, seed=seed)
        predictor = YOLOEVPSegPredictor(
            overrides={
                "imgsz": imgsz,
                "device": 0 if device.startswith("cuda") else "cpu",
                "verbose": False,
                "task": "segment",
                "mode": "predict",
            }
        )
        predictor.setup_model(model.model, verbose=False)
        vpe_list: List[torch.Tensor] = []
        for asset in support_assets:
            bx = asset["crop_bbox_xyxy"]
            visuals = {
                "bboxes": np.array([[float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])]], dtype=np.float64),
                "cls": np.array([0], dtype=np.int32),
            }
            predictor.set_prompts(visuals)
            vpe = predictor.get_vpe(str(asset["planta_unica_jpg"]))
            if vpe is not None:
                vpe_list.append(vpe.detach().clone())
        if not vpe_list:
            raise RuntimeError("Falha ao extrair Visual Prompt Embeddings (VPE) no YOLOE.")
        avg_vpe = F.normalize(torch.stack(vpe_list, dim=0).mean(dim=0), p=2, dim=-1)
        model.set_classes(["sunpatiens"], avg_vpe)
        model.predictor = None
        del predictor
    else:
        raise ValueError(f"Regime inválido em run_yoloe_open_or_fewshot_experiment: '{regime}'.")

    def infer_real(jpg_path: Path) -> Tuple[List[sam_pipe.Sam3Candidate], Optional[np.ndarray]]:
        im = cv2.imread(str(jpg_path), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"Erro ao ler '{jpg_path}'.")
        h, w = im.shape[:2]
        res = model.predict(
            source=im,
            conf=sam_pipe.RAW_INSTANCE_SCORE_FLOOR,
            imgsz=imgsz,
            retina_masks=True,
            device=0 if device.startswith("cuda") else "cpu",
            verbose=False,
        )[0]
        return _ultralytics_result_to_candidates(res, h, w), None

    res_path = finalize_baseline_experiment(
        config=config,
        split_records=split_records,
        morph_params=morph_params,
        exp_id=exp_id,
        grupo="C",
        modelo=variante,
        variante=variante,
        repo_or_ckpt=weights_pt,
        regime=regime,
        seed=seed,
        k=k,
        prompt_text=prompt_text,
        threshold_grid=threshold_grid,
        default_threshold=default_thr,
        calibration_metric=calibration_metric,
        infer_fn=infer_real,
        train_time_s=0.0,
        checkpoint_info={"weights": weights_pt, "regime": regime},
        device=device,
    )
    del model
    _release_cuda_memory()
    return res_path


# ==============================================================================
# [EN] Group C: Hybrid YOLO -> SAM Box Refiner
# [PT-BR] Grupo C: Híbrido YOLO -> Refinador SAM
# ==============================================================================

def _build_box_refiner(
    config: dict, device: str, use_fallback_sam: bool = False
) -> Tuple[Callable[[np.ndarray, Sequence[Tuple[float, float, float, float]]], List[Tuple[np.ndarray, float]]], Dict[str, Any]]:
    """
    [EN] Instantiates the SAM mask refiner used in the hybrid YOLO -> SAM pipeline:
    prefers ``facebook/sam3.1`` and falls back to ``facebook/sam-vit-base`` when requested
    or if SAM 3.1 cannot be loaded.
    Args:
        config: Loaded experiment YAML dictionary.
        device: Target execution device.
        use_fallback_sam: Force ``facebook/sam-vit-base`` instead of SAM 3.1.
    Returns:
        Tuple ``(refine_callable, refiner_metadata_dict)``.

    [PT-BR] Instancia refinador SAM (SAM 3.1 preferencial ou fallback ``facebook/sam-vit-base``)
    usado no pipeline híbrido YOLO -> SAM.
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
        device: Dispositivo de execução alvo.
        use_fallback_sam: Força uso de ``facebook/sam-vit-base`` em vez de SAM 3.1.
    Retorno:
        Tupla ``(funcao_refinadora, metadados_refinador)``.
    """
    hyb_cfg = config.get("modelos", {}).get("grupo_c_open_vocab_e_hibridos", {}).get("hibrido_yolo_sam", {})
    primary_repo = str(hyb_cfg.get("refinador_sam_repo_id", "facebook/sam3.1"))
    fallback_repo = str(hyb_cfg.get("fallback_sam_repo_id", "facebook/sam-vit-base"))

    if not use_fallback_sam:
        try:
            backend = sam_pipe.build_sam3_backend(primary_repo, config, backend_choice="auto", device=device)
            return backend.refine_boxes, backend.checkpoint_info
        except Exception:
            pass

    import torch
    from transformers import SamModel, SamProcessor

    hf_token = sam_pipe.get_hf_token(config)
    proc = SamProcessor.from_pretrained(fallback_repo, token=hf_token)
    model = SamModel.from_pretrained(fallback_repo, token=hf_token).to(device)
    model.eval()

    def refine_sam_v1(
        rgb: np.ndarray, boxes_xyxy: Sequence[Tuple[float, float, float, float]]
    ) -> List[Tuple[np.ndarray, float]]:
        if not boxes_xyxy:
            return []
        pil_img = Image.fromarray(rgb)
        out: List[Tuple[np.ndarray, float]] = []
        chunk_sz = 12
        for start in range(0, len(boxes_xyxy), chunk_sz):
            sub_boxes = [[float(v) for v in bx] for bx in boxes_xyxy[start : start + chunk_sz]]
            sam_inputs = proc(images=pil_img, input_boxes=[sub_boxes], return_tensors="pt").to(device)
            with torch.inference_mode():
                sam_out = model(**sam_inputs)
            post_masks = proc.image_processor.post_process_masks(
                sam_out.pred_masks.detach().cpu(),
                sam_inputs["original_sizes"].detach().cpu(),
                sam_inputs["reshaped_input_sizes"].detach().cpu(),
            )[0]
            ious = sam_out.iou_scores[0].detach().cpu().numpy()
            for bi in range(len(sub_boxes)):
                best_idx = int(np.argmax(ious[bi]))
                out.append((post_masks[bi, best_idx].numpy() > 0.0, float(ious[bi, best_idx])))
        return out

    return refine_sam_v1, {"backend": "transformers_sam_fallback", "repo_id": fallback_repo}


def _get_cached_box_refiner(
    config: dict, device: str, use_fallback_sam: bool = False
) -> Tuple[Callable[[np.ndarray, Sequence[Tuple[float, float, float, float]]], List[Tuple[np.ndarray, float]]], Dict[str, Any]]:
    """
    [EN] Returns a cached SAM box refiner to avoid reloading weights across ``K x seed`` loops.
    Args:
        config: Loaded experiment YAML dictionary.
        device: Target execution device.
        use_fallback_sam: Whether to use ``facebook/sam-vit-base`` fallback.
    Returns:
        Cached tuple ``(refine_callable, refiner_metadata_dict)``.

    [PT-BR] Retorna refinador SAM em cache para evitar recarregamento em loops ``K x seed``.
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
        device: Dispositivo de execução alvo.
        use_fallback_sam: Se usa fallback ``facebook/sam-vit-base``.
    Retorno:
        Tupla em cache ``(funcao_refinadora, metadados_refinador)``.
    """
    key = (device, bool(use_fallback_sam))
    if key not in _HYBRID_REFINER_CACHE:
        _HYBRID_REFINER_CACHE[key] = _build_box_refiner(
            config, device=device, use_fallback_sam=use_fallback_sam
        )
    return _HYBRID_REFINER_CACHE[key]


def run_hybrid_yolo_sam_experiment(
    config: dict,
    split_records: Dict[str, List[dict]],
    morph_params: mve.ParametrosMorfologia,
    regime: str,
    seed: int,
    k: Optional[int],
    fewshot_source: str,
    calibration_metric: str,
    device: str,
    use_fallback_sam: bool = False,
    epochs_override: Optional[int] = None,
    patience_override: Optional[int] = None,
    force: bool = False,
) -> Path:
    """
    [EN] Runs the hybrid two-stage pipeline: ``yolo11s-seg`` bounding-box proposals (trains
    the detector first if no checkpoint exists) + symmetric bbox dilation + SAM refinement.
    Args:
        config: Loaded experiment YAML dictionary.
        split_records: Dataset split dictionary.
        morph_params: Shared morphological filtering parameters.
        regime: ``"few_shot"`` or ``"full_supervision"``.
        seed: Random/sampling seed.
        k: Support size K for few-shot runs (or ``None``).
        fewshot_source: Single-plant asset representation.
        calibration_metric: Validation threshold calibration objective.
        device: Target execution device.
        use_fallback_sam: Force ``facebook/sam-vit-base`` refiner.
        epochs_override: Optional epoch override for detector training.
        patience_override: Optional patience override for detector training.
        force: Force re-execution if already cached.
    Returns:
        Path to ``resumo_execucao.json``.

    [PT-BR] Executa pipeline híbrido em dois estágios: caixas de ``yolo11s-seg`` (treina o
    detector primeiro se não houver checkpoint) + dilatação simétrica + refinamento SAM.
    Parâmetros:
        config: Dicionário YAML carregado do experimento.
        split_records: Dicionário de splits do dataset.
        morph_params: Parâmetros morfológicos compartilhados.
        regime: ``"few_shot"`` ou ``"full_supervision"``.
        seed: Semente aleatória/de amostragem.
        k: Número K de exemplares few-shot (ou ``None``).
        fewshot_source: Representação de planta única.
        calibration_metric: Critério de calibração em validação.
        device: Dispositivo de execução alvo.
        use_fallback_sam: Força refinador ``facebook/sam-vit-base``.
        epochs_override: Sobrescrita opcional de épocas para treino do detector.
        patience_override: Sobrescrita opcional de paciência para treino do detector.
        force: Força reexecução se já existir cache.
    Retorno:
        Caminho de ``resumo_execucao.json``.
    """
    sam_pipe.set_global_seed(seed)
    caminhos = config.get("caminhos", {})
    ckpt_root = sam_pipe.resolve_project_path(caminhos.get("checkpoints_dir", "checkpoints"))
    hyb_cfg = config.get("modelos", {}).get("grupo_c_open_vocab_e_hibridos", {}).get("hibrido_yolo_sam", {})
    y11_cfg = config.get("modelos", {}).get("grupo_b_supervisionados", {}).get("yolo11_seg", {})

    detector_base = str(hyb_cfg.get("detector_base", "yolo11s-seg"))
    dilate_pct = float(hyb_cfg.get("dilatacao_bbox_pct", 0.05))
    default_thr = float(hyb_cfg.get("box_conf_padrao", 0.25))
    threshold_grid = [float(x) for x in y11_cfg.get("conf_grid", [0.15, 0.20, 0.25, 0.30, 0.40, 0.50])]
    imgsz = int(y11_cfg.get("imgsz", 1024))
    iou_nms = float(y11_cfg.get("iou_nms", 0.60))

    exp_id = build_experiment_id(grupo="C", modelo="hibrido_yolo_sam", regime=regime, seed=seed, k=k)
    detector_exp_id = build_experiment_id(grupo="B", modelo=detector_base, regime=regime, seed=seed, k=k)

    done_path = _experiment_already_done(config, exp_id, force=force)
    if done_path is not None:
        return done_path

    best_pt = ckpt_root / detector_exp_id / "weights" / "best.pt"
    train_time_s = 0.0
    if not best_pt.is_file():
        _HYBRID_REFINER_CACHE.clear()
        _release_cuda_memory()
        t_start = time.perf_counter()
        run_yolo_seg_experiment(
            config=config,
            split_records=split_records,
            morph_params=morph_params,
            family_key="yolo11_seg",
            variante=detector_base,
            weights_pt=f"{detector_base}.pt",
            regime=regime,
            seed=seed,
            k=k,
            fewshot_source=fewshot_source,
            calibration_metric=calibration_metric,
            device=device,
            grupo="B",
            epochs_override=epochs_override,
            patience_override=patience_override,
            force=force,
        )
        train_time_s = time.perf_counter() - t_start
        _release_cuda_memory()
    if not best_pt.is_file():
        best_pt = ckpt_root / detector_exp_id / "weights" / "last.pt"

    refiner_fn, refiner_info = _get_cached_box_refiner(
        config, device=device, use_fallback_sam=use_fallback_sam
    )
    from ultralytics import YOLO  # type: ignore

    detector = YOLO(str(best_pt))

    def infer_real(jpg_path: Path) -> Tuple[List[sam_pipe.Sam3Candidate], Optional[np.ndarray]]:
        bgr = cv2.imread(str(jpg_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Erro ao ler '{jpg_path}'.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        det = detector.predict(
            source=bgr,
            conf=sam_pipe.RAW_INSTANCE_SCORE_FLOOR,
            iou=iou_nms,
            imgsz=imgsz,
            device=0 if device.startswith("cuda") else "cpu",
            verbose=False,
        )[0]
        if det.boxes is None or len(det.boxes) == 0:
            return [], None
        boxes_np = det.boxes.xyxy.detach().cpu().numpy()
        scores_np = det.boxes.conf.detach().cpu().numpy().reshape(-1)
        dilated: List[Tuple[float, float, float, float]] = []
        for bx in boxes_np:
            x1, y1, x2, y2 = [float(v) for v in bx]
            dx = (x2 - x1) * dilate_pct
            dy = (y2 - y1) * dilate_pct
            dilated.append(
                (max(0.0, x1 - dx), max(0.0, y1 - dy), min(float(w), x2 + dx), min(float(h), y2 + dy))
            )
        refined = refiner_fn(rgb, dilated)
        cands: List[sam_pipe.Sam3Candidate] = []
        for sc, db, (rm, _) in zip(scores_np, dilated, refined):
            if np.any(rm):
                cands.append(sam_pipe.Sam3Candidate(mask=rm, score=float(sc), box_xyxy=db))
        return cands, None

    ckpt_info = {
        "detector_checkpoint": sam_pipe.format_portable_path(best_pt),
        "detector_sha256": sam_pipe.compute_file_sha256_cached(best_pt),
        "dilatacao_bbox_pct": dilate_pct,
        "refinador_sam": refiner_info,
    }
    res_path = finalize_baseline_experiment(
        config=config,
        split_records=split_records,
        morph_params=morph_params,
        exp_id=exp_id,
        grupo="C",
        modelo="hibrido_yolo_sam",
        variante=f"{detector_base}+{refiner_info.get('repo_id', 'sam')}",
        repo_or_ckpt=sam_pipe.format_portable_path(best_pt),
        regime=regime,
        seed=seed,
        k=k,
        prompt_text=None,
        threshold_grid=threshold_grid,
        default_threshold=default_thr,
        calibration_metric=calibration_metric,
        infer_fn=infer_real,
        train_time_s=train_time_s,
        checkpoint_info=ckpt_info,
        device=device,
    )
    del detector
    _release_cuda_memory()
    return res_path


# ==============================================================================
# [EN] CLI Orchestration & Experiment Dispatch
# [PT-BR] Orquestração CLI e Despacho de Experimentos
# ==============================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """
    [EN] Parses command-line arguments for Groups B & C baseline training and inference.
    Args:
        argv: Optional argument sequence (defaults to ``sys.argv[1:]``).
    Returns:
        Parsed ``argparse.Namespace``.

    [PT-BR] Analisa argumentos CLI para treino e inferência dos Grupos B e C.
    Parâmetros:
        argv: Sequência opcional de argumentos (padrão: ``sys.argv[1:]``).
    Retorno:
        ``argparse.Namespace`` analisado.
    """
    parser = argparse.ArgumentParser(
        description="Treino e inferência unificada de baselines (Grupos B e C) no dataset SunPatiens."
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
        choices=(
            "yolov8_seg",
            "yolo11_seg",
            "mask_rcnn",
            "unet",
            "grounding_dino_sam",
            "yoloe",
            "hibrido_yolo_sam",
            "grupo_b",
            "grupo_c",
            "all",
        ),
        default=["all"],
        help="Modelos ou grupos a executar (padrão: all).",
    )
    parser.add_argument(
        "--yolo-variants",
        nargs="+",
        default=None,
        help="Subconjunto específico de variantes YOLO (ex.: yolov8n-seg yolo11s-seg).",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=("few_shot", "full_supervision", "zero_shot_texto", "few_shot_exemplar", "all"),
        default=["all"],
        help="Regimes experimentais a executar (padrão: all).",
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=None,
        help="Valores de K para few-shot (padrão: config_experimento.yaml).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Sementes experimentais (padrão: config_experimento.yaml [42..46]).",
    )
    parser.add_argument(
        "--fewshot-source",
        choices=("cena_isolada", "planta_unica", "ambos"),
        default="cena_isolada",
        help="Representação de planta única para treino few-shot dos baselines supervisionados.",
    )
    parser.add_argument(
        "--calibration-metric",
        choices=("f1", "recall", "recall_com_piso_precisao", "iou"),
        default="f1",
        help="Critério de seleção do limiar em val_calibracao.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Dispositivo de execução (padrão: cuda se disponível).",
    )
    parser.add_argument(
        "--sam-refiner-fallback",
        action="store_true",
        help="Força uso de facebook/sam-vit-base como refinador no híbrido YOLO->SAM.",
    )
    parser.add_argument(
        "--epochs-override",
        type=int,
        default=None,
        help="Sobrescreve o número de épocas de treino para execução em GPU única.",
    )
    parser.add_argument(
        "--patience-override",
        type=int,
        default=None,
        help="Sobrescreve a paciência do early stopping em val_calibracao.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reexecuta experimentos mesmo que resumo_execucao.json já exista.",
    )
    return parser.parse_args(argv)


def _expand_selected_models(requested: Sequence[str]) -> set[str]:
    """
    [EN] Expands group aliases (``grupo_b``, ``grupo_c``, ``all``) into individual model names.
    Args:
        requested: Sequence of requested model or alias strings.
    Returns:
        Set of concrete baseline model keys.

    [PT-BR] Expande aliases ``grupo_b``, ``grupo_c`` e ``all`` para nomes individuais de modelos.
    Parâmetros:
        requested: Sequência de strings de modelos ou aliases solicitados.
    Retorno:
        Conjunto de chaves concretas de baselines.
    """
    s = set(requested)
    out: set[str] = set()
    grupo_b = {"yolov8_seg", "yolo11_seg", "mask_rcnn", "unet"}
    grupo_c = {"grounding_dino_sam", "yoloe", "hibrido_yolo_sam"}
    if "all" in s:
        return grupo_b | grupo_c
    if "grupo_b" in s:
        out |= grupo_b
    if "grupo_c" in s:
        out |= grupo_c
    out |= s & (grupo_b | grupo_c)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    [EN] Main CLI entry point orchestrating all selected Group B and C baseline runs.
    Loads ``.env`` (``HF_TOKEN``), YAML config, splits, runs each model/regime combination,
    releases CUDA memory between families, and exports ``outputs/treino_baselines_metricas.csv``.
    Args:
        argv: Optional CLI argument sequence.
    Returns:
        Process exit code (``0`` on success).

    [PT-BR] Ponto de entrada CLI principal orquestrando baselines dos Grupos B e C.
    Carrega ``.env`` (``HF_TOKEN``), YAML, splits, executa cada combinação modelo/regime,
    libera memória CUDA entre famílias e exporta ``outputs/treino_baselines_metricas.csv``.
    Parâmetros:
        argv: Sequência opcional de argumentos CLI.
    Retorno:
        Código de saída do processo (``0`` em sucesso).
    """
    args = parse_args(argv)
    sam_pipe.load_dotenv_safe(PROJECT_ROOT / ".env")
    config = sam_pipe.load_experiment_config(sam_pipe.resolve_project_path(args.config))
    morph_params = sam_pipe.get_morphology_params(config)
    split_records = sam_pipe.load_split_records(config)

    exp_cfg = config.get("experimento", {})
    k_values = args.k_values if args.k_values is not None else [int(k) for k in exp_cfg.get("k_valores", [1, 3, 5, 10, 20])]
    seeds = args.seeds if args.seeds is not None else [int(s) for s in exp_cfg.get("seeds", [42, 43, 44, 45, 46])]
    seed_principal = int(exp_cfg.get("seed_principal", 42))
    prompts_texto = list(config.get("prompts_sam", {}).get("prompts_texto_sunpatiens", ["sunpatiens plant"]))

    if args.device:
        device = args.device
    else:
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    selected_models = _expand_selected_models(args.models)
    req_regimes = set(args.regimes)
    run_all_regimes = "all" in req_regimes

    sup_cfg = config.get("modelos", {}).get("grupo_b_supervisionados", {})
    ov_cfg = config.get("modelos", {}).get("grupo_c_open_vocab_e_hibridos", {})

    # 1. YOLOv8-seg e YOLO11-seg
    for fam_key in ("yolov8_seg", "yolo11_seg"):
        if fam_key not in selected_models:
            continue
        fam_cfg = sup_cfg.get(fam_key, {})
        variantes = list(fam_cfg.get("variantes", []))
        pesos = list(fam_cfg.get("pesos_iniciais", [f"{v}.pt" for v in variantes]))
        for var_name, pt_name in zip(variantes, pesos):
            if args.yolo_variants and var_name not in args.yolo_variants:
                continue
            if run_all_regimes or "few_shot" in req_regimes:
                if args.yolo_variants is not None or var_name in ("yolov8s-seg", "yolo11s-seg"):
                    for k_val in k_values:
                        for s_val in seeds:
                            run_yolo_seg_experiment(
                                config, split_records, morph_params,
                                family_key=fam_key, variante=var_name, weights_pt=pt_name,
                                regime="few_shot", seed=s_val, k=k_val,
                                fewshot_source=args.fewshot_source,
                                calibration_metric=args.calibration_metric,
                                device=device,
                                epochs_override=args.epochs_override,
                                patience_override=args.patience_override,
                                force=args.force,
                            )
            if run_all_regimes or "full_supervision" in req_regimes:
                for s_val in seeds:
                    run_yolo_seg_experiment(
                        config, split_records, morph_params,
                        family_key=fam_key, variante=var_name, weights_pt=pt_name,
                        regime="full_supervision", seed=s_val, k=None,
                        fewshot_source=args.fewshot_source,
                        calibration_metric=args.calibration_metric,
                        device=device,
                        epochs_override=args.epochs_override,
                        patience_override=args.patience_override,
                        force=args.force,
                    )

    # 2. Mask R-CNN ResNet-50-FPN
    if "mask_rcnn" in selected_models:
        if run_all_regimes or "few_shot" in req_regimes:
            for k_val in k_values:
                for s_val in seeds:
                    run_mask_rcnn_experiment(
                        config, split_records, morph_params,
                        regime="few_shot", seed=s_val, k=k_val,
                        fewshot_source=args.fewshot_source,
                        calibration_metric=args.calibration_metric,
                        device=device,
                        epochs_override=args.epochs_override,
                        patience_override=args.patience_override,
                        force=args.force,
                    )
        if run_all_regimes or "full_supervision" in req_regimes:
            for s_val in seeds:
                run_mask_rcnn_experiment(
                    config, split_records, morph_params,
                    regime="full_supervision", seed=s_val, k=None,
                    fewshot_source=args.fewshot_source,
                    calibration_metric=args.calibration_metric,
                    device=device,
                    epochs_override=args.epochs_override,
                    patience_override=args.patience_override,
                    force=args.force,
                )

    # 3. U-Net ResNet-34
    if "unet" in selected_models:
        if run_all_regimes or "few_shot" in req_regimes:
            for k_val in k_values:
                for s_val in seeds:
                    run_unet_experiment(
                        config, split_records, morph_params,
                        regime="few_shot", seed=s_val, k=k_val,
                        fewshot_source=args.fewshot_source,
                        calibration_metric=args.calibration_metric,
                        device=device,
                        epochs_override=args.epochs_override,
                        patience_override=args.patience_override,
                        force=args.force,
                    )
        if run_all_regimes or "full_supervision" in req_regimes:
            for s_val in seeds:
                run_unet_experiment(
                    config, split_records, morph_params,
                    regime="full_supervision", seed=s_val, k=None,
                    fewshot_source=args.fewshot_source,
                    calibration_metric=args.calibration_metric,
                    device=device,
                    epochs_override=args.epochs_override,
                    patience_override=args.patience_override,
                    force=args.force,
                )

    # 4. Grounding DINO + SAM
    if "grounding_dino_sam" in selected_models:
        if run_all_regimes or "zero_shot_texto" in req_regimes:
            for p_idx, p_txt in enumerate(prompts_texto, start=1):
                run_grounding_dino_sam_experiment(
                    config, split_records, morph_params,
                    prompt_text=p_txt, prompt_idx=p_idx, seed=seed_principal,
                    calibration_metric=args.calibration_metric,
                    device=device,
                    force=args.force,
                )
        _GD_SAM_CACHE.clear()
        _release_cuda_memory()

    # 5. YOLOE
    if "yoloe" in selected_models:
        ye_cfg = ov_cfg.get("yoloe", {})
        ye_var = str(ye_cfg.get("variante", "yoloe-11s-seg"))
        ye_pt = str(ye_cfg.get("pesos_iniciais", "yoloe-11s-seg.pt"))
        if run_all_regimes or "zero_shot_texto" in req_regimes:
            for p_idx, p_txt in enumerate(prompts_texto, start=1):
                run_yoloe_open_or_fewshot_experiment(
                    config, split_records, morph_params,
                    regime="zero_shot_texto", seed=seed_principal, k=None,
                    prompt_text=p_txt, prompt_idx=p_idx,
                    calibration_metric=args.calibration_metric,
                    device=device,
                    force=args.force,
                )
        if run_all_regimes or "few_shot_exemplar" in req_regimes or "few_shot" in req_regimes:
            for k_val in k_values:
                for s_val in seeds:
                    run_yoloe_open_or_fewshot_experiment(
                        config, split_records, morph_params,
                        regime="few_shot_exemplar", seed=s_val, k=k_val,
                        prompt_text=None, prompt_idx=None,
                        calibration_metric=args.calibration_metric,
                        device=device,
                        force=args.force,
                    )
        if run_all_regimes or "full_supervision" in req_regimes:
            for s_val in seeds:
                run_yolo_seg_experiment(
                    config, split_records, morph_params,
                    family_key="yoloe", variante=ye_var, weights_pt=ye_pt,
                    regime="full_supervision", seed=s_val, k=None,
                    fewshot_source=args.fewshot_source,
                    calibration_metric=args.calibration_metric,
                    device=device, grupo="C",
                    epochs_override=args.epochs_override,
                    patience_override=args.patience_override,
                    force=args.force,
                )

    # 6. Híbrido YOLO -> SAM
    if "hibrido_yolo_sam" in selected_models:
        if run_all_regimes or "few_shot" in req_regimes:
            for k_val in k_values:
                for s_val in seeds:
                    run_hybrid_yolo_sam_experiment(
                        config, split_records, morph_params,
                        regime="few_shot", seed=s_val, k=k_val,
                        fewshot_source=args.fewshot_source,
                        calibration_metric=args.calibration_metric,
                        device=device,
                        use_fallback_sam=args.sam_refiner_fallback,
                        epochs_override=args.epochs_override,
                        patience_override=args.patience_override,
                        force=args.force,
                    )
        if run_all_regimes or "full_supervision" in req_regimes:
            for s_val in seeds:
                run_hybrid_yolo_sam_experiment(
                    config, split_records, morph_params,
                    regime="full_supervision", seed=s_val, k=None,
                    fewshot_source=args.fewshot_source,
                    calibration_metric=args.calibration_metric,
                    device=device,
                    use_fallback_sam=args.sam_refiner_fallback,
                    epochs_override=args.epochs_override,
                    patience_override=args.patience_override,
                    force=args.force,
                )
        _HYBRID_REFINER_CACHE.clear()
        _release_cuda_memory()

    cache_root = sam_pipe.resolve_project_path(
        config.get("caminhos", {}).get("cache_predicoes_dir", "cache_predicoes")
    )
    index_csv = cache_root / "indice_experimentos.csv"
    out_dir = sam_pipe.resolve_project_path(
        config.get("caminhos", {}).get("resultados_dir", "outputs")
    )
    if index_csv.is_file():
        out_dir.mkdir(parents=True, exist_ok=True)
        with index_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = [
                r for r in csv.DictReader(handle)
                if str(r.get("grupo", "")).strip() in ("B", "C")
            ]
        if rows:
            with (out_dir / "treino_baselines_metricas.csv").open(
                "w", encoding="utf-8-sig", newline=""
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=list(sam_pipe.INDEX_CSV_COLUMNS))
                writer.writeheader()
                for r in rows:
                    writer.writerow(r)

    return 0


if __name__ == "__main__":
    sys.exit(main())
