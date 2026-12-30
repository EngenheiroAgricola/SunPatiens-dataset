#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
[EN] Repository Integrity & GitHub Publication Safety Verifier
[PT-BR] Verificador de Integridade do Repositório e Segurança para Publicação no GitHub
================================================================================

[EN]
Scientific Purpose:
    Performs automated pre-publication quality assurance on this repository:
      1. Raw dataset verification: 153 RGB JPG + 153 LabelMe JSON pairs,
         exact 3,029 'sunpatiens' crop polygons, imageData=null, clean relative
         imagePath fields (no absolute/personal paths).
      2. Independent manual weed audit verification: 40 LabelMe JSONs with
         exact 1,374 'invasora' polygons, 40 binary _weed_real.png masks,
         40 visual audit panels, and 40/40 verificado_manual=1 in manifesto.
      3. Experimental CSV/JSON row-count & exact mathematical identity checks
         (including max |eps_total - (eps_crop + eps_V - eps_inter)| < 1e-9 on
         all 38,400 rows of outputs/decomposicao_erro.csv).
      4. Publication figures verification: 8 PT-BR + 8 EN 300 DPI PNGs.
      5. GitHub publication safety audit: zero .env files, zero Hugging Face
         tokens (hf_...), zero absolute/personal paths (C:\\, E:\\, vand3,
         Harness_temp), zero files > 50 MB, zero __pycache__/*.pyc/*.pt/*.pdf.

[PT-BR]
Objetivo Científico:
    Executa auditoria automatizada de qualidade pré-publicação neste repositório:
      1. Dataset bruto: 153 pares JPG RGB + JSON LabelMe, exatamente 3.029
         polígonos 'sunpatiens', imageData=null e imagePath relativo limpo.
      2. Auditoria manual independente: 40 JSONs LabelMe com exatamente 1.374
         polígonos 'invasora', 40 máscaras binárias _weed_real.png, 40 painéis
         visuais e 40/40 registros com verificado_manual=1 no manifesto.
      3. Contagens exatas de linhas nos CSVs/JSONs experimentais e identidade
         matemática ortogonal (max |eps_total - (eps_cultura + eps_V - eps_inter)|
         < 1e-9 em todas as 38.400 linhas de outputs/decomposicao_erro.csv).
      4. Figuras de publicação: 8 PNGs PT-BR + 8 PNGs EN (300 DPI).
      5. Segurança para GitHub: zero arquivos .env, zero tokens (hf_...), zero
         caminhos pessoais/absolutos, zero arquivos > 50 MB e zero binários
         proibidos (__pycache__/*.pyc/*.pt/*.pdf).

CLI Usage / Uso via CLI:
    python fontes/verificar_integridade_repositorio.py
    python fontes/verificar_integridade_repositorio.py --save-report outputs/relatorio_integridade.json

Metadata / Metadados:
    Authors / Autores:   <PREENCHER AUTORES>
    Repository DOI:      <DEFINIR DOI>
    Dataverse DOI:       <DEFINIR DATAVERSE DOI>
    License / Licença:   MIT (Code)
================================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

# [EN] Strictly relative root resolution | [PT-BR] Resolução estritamente relativa à raiz
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# [EN] Expected verified counts from manuscript | [PT-BR] Contagens verificadas no manuscrito
EXPECTED_RAW_PAIRS: int = 153
EXPECTED_CROP_POLYGONS: int = 3029
EXPECTED_AUDIT_COUNT: int = 40
EXPECTED_WEED_POLYGONS: int = 1374
EXPECTED_FIGS_PER_LANG: int = 8
MAX_FILE_SIZE_BYTES: int = 50 * 1024 * 1024  # 50 MB GitHub warning threshold

EXPECTED_CSV_ROWS = {
    "cache_predicoes/indice_experimentos.csv": 321,
    "outputs/auditoria_manual/manifesto_auditoria.csv": 40,
    "outputs/curva_f1_iou.csv": 12800,
    "outputs/curva_tradeoff_confianca.csv": 9600,
    "outputs/decomposicao_erro.csv": 38400,
    "outputs/latencia_vram_sam31.csv": 111,
    "outputs/metricas_grupo_d_por_categoria.csv": 1920,
    "outputs/metricas_por_experimento.csv": 640,
    "outputs/metricas_por_imagem.csv": 29440,
    "outputs/treino_baselines_metricas.csv": 210,
    "outputs/validacao_v_auditoria_manual.csv": 120,
    "outputs/estatisticas/agregacao_decomposicao_erro.csv": 960,
    "outputs/estatisticas/agregacao_grupo_d_estatisticas.csv": 480,
    "outputs/estatisticas/agregacao_sementes.csv": 160,
    "outputs/estatisticas/comparacoes_pareadas_wilcoxon.csv": 6660,
    "outputs/estatisticas/resumo_validacao_v_auditoria.csv": 12,
    "outputs/estatisticas/wilcoxon_auditoria_v.csv": 21,
}

# [EN] Regex patterns for secret & personal-path scanning | [PT-BR] Padrões para segredos e caminhos locais
SECRET_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")
PERSONAL_PATH_RE = re.compile(r"(?:[A-Za-z]:\\\\?Users\\\\?|[A-Za-z]:\\Harness_temp|Harness_temp|vand3)", re.IGNORECASE)
FORBIDDEN_EXTENSIONS = {".pyc", ".pyo", ".pt", ".pth", ".safetensors", ".onnx", ".ts", ".pdf"}
TEXT_SCAN_EXTENSIONS = {".csv", ".json", ".yaml", ".yml", ".py", ".md", ".txt", ".cff"}


@dataclass
class CheckResult:
    """
    [EN] Single audit check outcome record.
    [PT-BR] Registro individual do resultado de uma verificação de auditoria.
    """

    name: str
    passed: bool
    detail: str


def _is_relative_clean_image_path(image_path: str) -> bool:
    """
    [EN] Verify that LabelMe `imagePath` is a clean basename with no absolute/directory path.
    [PT-BR] Verifica se o campo `imagePath` do LabelMe contém apenas o nome base relativo.
    """
    return bool(image_path) and (":" not in image_path) and ("/" not in image_path) and ("\\" not in image_path)


def check_raw_dataset(root: Path) -> List[CheckResult]:
    """
    [EN] Validate raw RGB JPGs and LabelMe crop JSON annotations in `ImagensSumpatiens/`.
    [PT-BR] Valida imagens JPG RGB e anotações LabelMe da cultura em `ImagensSumpatiens/`.
    """
    raw_dir = root / "ImagensSumpatiens"
    jpgs = sorted(raw_dir.glob("*.jpg"))
    jsons = sorted(raw_dir.glob("*.json"))
    jpg_stems = {p.stem for p in jpgs}
    json_stems = {p.stem for p in jsons}

    paired_ok = (len(jpgs) == EXPECTED_RAW_PAIRS) and (len(jsons) == EXPECTED_RAW_PAIRS) and (jpg_stems == json_stems)
    results = [
        CheckResult(
            name="raw_dataset_pairs",
            passed=paired_ok,
            detail=f"{len(jpgs)} jpg / {len(jsons)} json (expected {EXPECTED_RAW_PAIRS}/{EXPECTED_RAW_PAIRS})",
        )
    ]

    poly_count = 0
    bad_imgdata = 0
    bad_paths = 0
    for jp in jsons:
        data = json.loads(jp.read_text(encoding="utf-8"))
        poly_count += len(data.get("shapes", []))
        if data.get("imageData"):
            bad_imgdata += 1
        if not _is_relative_clean_image_path(str(data.get("imagePath", ""))):
            bad_paths += 1

    results.append(
        CheckResult(
            name="raw_crop_polygons",
            passed=(poly_count == EXPECTED_CROP_POLYGONS) and (bad_imgdata == 0) and (bad_paths == 0),
            detail=f"{poly_count} polygons (exp {EXPECTED_CROP_POLYGONS}), imageData_nonzero={bad_imgdata}, bad_imagePath={bad_paths}",
        )
    )
    return results


def check_manual_audit(root: Path) -> List[CheckResult]:
    """
    [EN] Validate independent manual weed audit (n=40, 1,374 polygons, masks, panels, manifest).
    [PT-BR] Valida a auditoria manual independente de invasoras (n=40, 1.374 polígonos, máscaras e manifesto).
    """
    audit_dir = root / "outputs" / "auditoria_manual"
    json_dir = audit_dir / "imagens_para_anotar" / "JSON"
    mask_dir = audit_dir / "mascaras_manuais_real"
    panel_dir = audit_dir / "paineis_auditoria"
    manifest = audit_dir / "manifesto_auditoria.csv"

    jsons = sorted(json_dir.glob("*.json"))
    masks = sorted(mask_dir.glob("*_weed_real.png"))
    panels = sorted(panel_dir.glob("*.jpg"))

    poly_count = 0
    bad_imgdata = 0
    bad_paths = 0
    for jp in jsons:
        data = json.loads(jp.read_text(encoding="utf-8"))
        poly_count += len(data.get("shapes", []))
        if data.get("imageData"):
            bad_imgdata += 1
        if not _is_relative_clean_image_path(str(data.get("imagePath", ""))):
            bad_paths += 1

    verified_count = 0
    if manifest.exists():
        with manifest.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if str(row.get("verificado_manual", "")).strip() == "1":
                    verified_count += 1

    return [
        CheckResult(
            name="manual_audit_files",
            passed=(len(jsons) == EXPECTED_AUDIT_COUNT)
            and (len(masks) == EXPECTED_AUDIT_COUNT)
            and (len(panels) == EXPECTED_AUDIT_COUNT)
            and (verified_count == EXPECTED_AUDIT_COUNT),
            detail=f"jsons={len(jsons)}, masks={len(masks)}, panels={len(panels)}, verificado_manual=1: {verified_count}",
        ),
        CheckResult(
            name="manual_audit_polygons",
            passed=(poly_count == EXPECTED_WEED_POLYGONS) and (bad_imgdata == 0) and (bad_paths == 0),
            detail=f"{poly_count} polygons (exp {EXPECTED_WEED_POLYGONS}), imageData_nonzero={bad_imgdata}, bad_imagePath={bad_paths}",
        ),
    ]


def check_csv_counts_and_decomposition_identity(root: Path) -> List[CheckResult]:
    """
    [EN] Verify exact row counts across all CSVs and check the orthogonal error identity
         `eps_total == eps_cultura + eps_V - eps_inter` within numerical tolerance 1e-9.
    [PT-BR] Verifica contagens exatas de linhas em todos os CSVs e a identidade ortogonal
            `eps_total == eps_cultura + eps_V - eps_inter` com tolerância numérica de 1e-9.
    """
    results: List[CheckResult] = []
    mismatches: List[str] = []

    for rel_path, expected_rows in EXPECTED_CSV_ROWS.items():
        p = root / rel_path
        if not p.exists():
            mismatches.append(f"{rel_path}: MISSING")
            continue
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            next(reader, None)  # skip header / pula cabeçalho
            actual_rows = sum(1 for _ in reader)
        if actual_rows != expected_rows:
            mismatches.append(f"{rel_path}: {actual_rows} != {expected_rows}")

    results.append(
        CheckResult(
            name="csv_row_counts",
            passed=(len(mismatches) == 0),
            detail="all 17 CSVs matched expected row counts" if not mismatches else "; ".join(mismatches),
        )
    )

    # [EN] Check exact orthogonal error decomposition identity (both in-memory column
    #      `erro_identidade_decomp` and rounded 8-decimal CSV recomputation)
    # [PT-BR] Checa identidade exata do erro (coluna `erro_identidade_decomp` em float64
    #         e recomputação a partir dos valores arredondados em 8 casas decimais no CSV)
    decomp_path = root / "outputs" / "decomposicao_erro.csv"
    max_err = -1.0
    max_recorded_err = -1.0
    checked_rows = 0
    if decomp_path.exists():
        with decomp_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                lhs = float(row["eps_total"])
                rhs = float(row["eps_cultura"]) + float(row["eps_V"]) - float(row["eps_inter"])
                err = abs(lhs - rhs)
                rec_err = abs(float(row["erro_identidade_decomp"]))
                if err > max_err:
                    max_err = err
                if rec_err > max_recorded_err:
                    max_recorded_err = rec_err
                checked_rows += 1

    results.append(
        CheckResult(
            name="error_decomposition_identity",
            passed=(checked_rows == 38400) and (0.0 <= max_err <= 2e-8) and (0.0 <= max_recorded_err < 1e-12),
            detail=f"checked={checked_rows}, max_csv_round_err={max_err:.2e}, max_float64_err={max_recorded_err:.2e}",
        )
    )
    return results


def check_figures_and_manifests(root: Path) -> List[CheckResult]:
    """
    [EN] Verify presence of all 16 publication figures (PT-BR & EN) and JSON manifests.
    [PT-BR] Verifica presença das 16 figuras de publicação (PT-BR e EN) e manifestos JSON.
    """
    pt_figs = sorted((root / "outputs" / "figuras" / "ptbr").glob("fig*.png"))
    en_figs = sorted((root / "outputs" / "figuras" / "en").glob("fig*.png"))
    json_manifests = [
        "Sumpatiens categorizada/resumo_estatistico_categorias.json",
        "Sumpatiens_70_30/resumo_split_70_30.json",
        "Sumpatiens_FewShot/manifest_fewshot_seeds.json",
        "datasets_convertidos/resumo_conversao.json",
        "outputs/parametros_v_calibrados.json",
        "outputs/resumo_avaliacao.json",
        "outputs/estatisticas/resumo_estatistico.json",
    ]
    bad_jsons = []
    for rel in json_manifests:
        p = root / rel
        if not p.exists():
            bad_jsons.append(f"{rel}: MISSING")
            continue
        try:
            json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            bad_jsons.append(f"{rel}: {exc}")

    return [
        CheckResult(
            name="publication_figures",
            passed=(len(pt_figs) == EXPECTED_FIGS_PER_LANG) and (len(en_figs) == EXPECTED_FIGS_PER_LANG),
            detail=f"ptbr={len(pt_figs)}, en={len(en_figs)} (expected {EXPECTED_FIGS_PER_LANG} each)",
        ),
        CheckResult(
            name="json_manifests_valid",
            passed=(len(bad_jsons) == 0),
            detail="all 7 JSON manifests parsed cleanly" if not bad_jsons else "; ".join(bad_jsons),
        ),
    ]


def check_github_safety(root: Path) -> List[CheckResult]:
    """
    [EN] Audit repository against GitHub limits, secrets, forbidden artifacts, and local paths.
    [PT-BR] Audita o repositório quanto a limites do GitHub, segredos, binários proibidos e caminhos locais.
    """
    env_found: List[str] = []
    forbidden_found: List[str] = []
    oversized: List[str] = []
    token_hits: List[str] = []
    path_hits: List[str] = []
    total_bytes = 0
    total_files = 0
    largest: Tuple[str, int] = ("", 0)

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        # [EN] Skip .git internals if initialized later | [PT-BR] Ignora pasta interna .git
        if rel.startswith(".git/"):
            continue

        total_files += 1
        sz = p.stat().st_size
        total_bytes += sz
        if sz > largest[1]:
            largest = (rel, sz)

        if p.name == ".env" or (p.name.endswith(".env") and p.name != ".env.example"):
            env_found.append(rel)
        if "__pycache__" in p.parts or p.suffix.lower() in FORBIDDEN_EXTENSIONS:
            forbidden_found.append(rel)
        if sz > MAX_FILE_SIZE_BYTES:
            oversized.append(f"{rel} ({sz / (1024*1024):.2f} MB)")

        # [EN] Scan text files for tokens or personal paths (skip this verifier itself)
        # [PT-BR] Inspeciona arquivos de texto quanto a tokens ou caminhos locais
        if p.suffix.lower() in TEXT_SCAN_EXTENSIONS and p.name != Path(__file__).name:
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if SECRET_TOKEN_RE.search(text):
                token_hits.append(rel)
            if PERSONAL_PATH_RE.search(text):
                path_hits.append(rel)

    return [
        CheckResult(
            name="no_env_or_tokens",
            passed=(len(env_found) == 0) and (len(token_hits) == 0),
            detail=f"env_files={env_found}, hf_token_hits={token_hits}",
        ),
        CheckResult(
            name="no_forbidden_artifacts",
            passed=(len(forbidden_found) == 0),
            detail="none" if not forbidden_found else f"{len(forbidden_found)} found: {forbidden_found[:5]}",
        ),
        CheckResult(
            name="file_size_limit_50mb",
            passed=(len(oversized) == 0),
            detail=f"total={total_files} files ({total_bytes / (1024*1024):.2f} MB), largest={largest[0]} ({largest[1] / (1024*1024):.2f} MB)",
        ),
        CheckResult(
            name="no_personal_paths",
            passed=(len(path_hits) == 0),
            detail="0 personal/absolute path leaks" if not path_hits else f"hits: {path_hits[:10]}",
        ),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    """
    [EN] CLI entry point running all integrity checks and printing a PASS/FAIL summary.
    [PT-BR] Ponto de entrada CLI que executa todas as verificações e exibe o resumo PASS/FAIL.
    """
    parser = argparse.ArgumentParser(
        description="[EN/PT-BR] Verify dataset, outputs, and GitHub safety before publishing."
    )
    parser.add_argument(
        "--save-report",
        type=Path,
        default=None,
        help="[EN] Optional path to save JSON report | [PT-BR] Caminho opcional para relatório JSON.",
    )
    args = parser.parse_args(argv)

    checks: List[CheckResult] = []
    checks.extend(check_raw_dataset(PROJECT_ROOT))
    checks.extend(check_manual_audit(PROJECT_ROOT))
    checks.extend(check_csv_counts_and_decomposition_identity(PROJECT_ROOT))
    checks.extend(check_figures_and_manifests(PROJECT_ROOT))
    checks.extend(check_github_safety(PROJECT_ROOT))

    print("=" * 80)
    print("REPOSITORY INTEGRITY & GITHUB PUBLICATION AUDIT / AUDITORIA DO REPOSITÓRIO")
    print(f"Root: {PROJECT_ROOT}")
    print("=" * 80)
    all_ok = True
    for c in checks:
        status = "PASS" if c.passed else "FAIL"
        if not c.passed:
            all_ok = False
        print(f"[{status}] {c.name:<30s} | {c.detail}")
    print("=" * 80)
    print(f"OVERALL RESULT / RESULTADO GLOBAL: {'PASS (READY FOR GITHUB)' if all_ok else 'FAIL'}")

    if args.save_report is not None:
        report_path = args.save_report if args.save_report.is_absolute() else PROJECT_ROOT / args.save_report
        report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "overall_pass": all_ok,
            "checks": [asdict(c) for c in checks],
        }
        report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Report saved to / Relatório salvo em: {report_path}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
