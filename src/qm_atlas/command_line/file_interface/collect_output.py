"""Assemble existing result files and compound-local summaries into a flat directory.

Collection does not select states, rank pKas, or create summaries. The
compound-local ``<compound>_summary.csv`` and ``<compound>_summary_wide.csv`` are
combined into ``summary.csv`` and ``summary_wide.csv``. Combined tables prepend ``Name`` only, use a union of columns with empty absent fields,
and preserve explicit ``NaN`` values. Recollection replaces combined tables and
removes outputs whose sources no longer exist.
"""

import logging
import shutil
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from rdkit import Chem

from qm_atlas.command_line.file_interface import compound_dir
from qm_atlas.command_line.file_interface.input_file import INPUT_TABLE_FILE
from qm_atlas.command_line.utils.extended_precision_sdwriter import ExtendedPrecisionSDWriter

_logger = logging.getLogger(__name__)
OUTPUT_DIR_NAME = "collected_results"
NAME_COLUMN = "Name"
COMBINED_CONFORMER_CSV = "all_conformer_properties.csv"
COMBINED_SUMMARY_LONG_CSV = "summary.csv"
COMBINED_SUMMARY_WIDE_CSV = "summary_wide.csv"


def collect_files(
    cpd_dirs: list[compound_dir.CpdDir],
    target_dir: Path,
    results_directory: Path | None = None,
    use_v2000: bool = False,
) -> None:
    """Collect results; the optional results root supplies ``input_table.csv``."""
    _check_output_collisions(cpd_dirs)
    target_dir.mkdir(parents=True, exist_ok=True)
    for cpd_dir in cpd_dirs:
        _logger.info(f"Collecting results for {cpd_dir.cpd_name}")
        extract_results(cpd_dir, target_dir, use_v2000=use_v2000)
    _copy_input_table(results_directory, target_dir)
    _write_combined_csvs(cpd_dirs, target_dir)


def extract_results(
    cpd_dir: compound_dir.CpdDir, target_dir: Path, use_v2000: bool = False
) -> None:
    """Extract state conformers and copy existing per-compound source tables."""
    for state_name in cpd_dir.registry_handler.get_registered_names():
        if cpd_dir.has_results_for_name(state_name):
            _collect_state_results(cpd_dir, state_name, target_dir, use_v2000=use_v2000)
    _copy_bookkeeping_files(cpd_dir, target_dir)


def _collect_state_results(
    cpd_dir: compound_dir.CpdDir,
    state_name: str,
    target_dir: Path,
    use_v2000: bool,
) -> None:
    """Merge conformer SDFs and zip COSMO files for a single state."""
    result_files = cpd_dir.get_result_files(state_name)
    if not result_files:
        return
    merged_sdf_file = target_dir / f"{state_name}.sdf"
    with ExtendedPrecisionSDWriter(str(merged_sdf_file.resolve())) as writer:
        if use_v2000:
            writer.SetForceV3000(False)
        for sdf_file in result_files:
            with Chem.SDMolSupplier(str(sdf_file.resolve()), removeHs=False) as supplier:
                mol = next(supplier, None)
                if mol is None:
                    _logger.warning(f"Could not read molecule from {sdf_file}, skipping")
                    continue
                writer.write(mol)
    cosmo_files = [
        cosmo_file
        for sdf_file in result_files
        if (cosmo_file := cpd_dir.get_associated_cosmo_file(sdf_file)).exists()
    ]
    if cosmo_files:
        with ZipFile(target_dir / f"{state_name}_cosmo.zip", "w") as zipf:
            for cosmo_file in cosmo_files:
                zipf.write(cosmo_file, arcname=cosmo_file.name)


def _bookkeeping_files(cpd_dir: compound_dir.CpdDir) -> list[Path]:
    files = [
        cpd_dir.molecule_csv,
        cpd_dir.conformer_csv,
        cpd_dir.pka_csv,
        cpd_dir.solubility_screening_csv,
        cpd_dir.cocrystal_screening_csv,
    ]
    return [csv_file for csv_file in files if csv_file.is_file()]


def _check_output_collisions(cpd_dirs: list[compound_dir.CpdDir]) -> None:
    """Reject cross-compound flat filenames before any output is written."""
    reserved = (
        COMBINED_CONFORMER_CSV,
        COMBINED_SUMMARY_LONG_CSV,
        COMBINED_SUMMARY_WIDE_CSV,
        INPUT_TABLE_FILE,
    )
    owners: dict[str, str] = {name: "combined output" for name in reserved}
    collisions: list[str] = []
    for cpd_dir in cpd_dirs:
        owner_id = str(cpd_dir.dir.resolve())
        names = [csv_file.name for csv_file in _bookkeeping_files(cpd_dir)]
        for state_name in cpd_dir.registry_handler.get_registered_names():
            if cpd_dir.has_results_for_name(state_name):
                names += [f"{state_name}.sdf", f"{state_name}_cosmo.zip"]
        for name in names:
            owner = owners.setdefault(name, owner_id)
            if owner != owner_id:
                collisions.append(f"{name} ({owner}, {owner_id})")
    if collisions:
        raise ValueError(
            f"Collected output files would collide across compound directories: {collisions}. "
            "Rename the conflicting compounds or states; nothing was collected."
        )


def _copy_bookkeeping_files(cpd_dir: compound_dir.CpdDir, target_dir: Path) -> None:
    for csv_file in _bookkeeping_files(cpd_dir):
        shutil.copyfile(csv_file, target_dir / csv_file.name)


def _copy_input_table(results_directory: Path | None, target_dir: Path) -> None:
    if results_directory is None:
        _logger.warning(f"No results directory given; {INPUT_TABLE_FILE} is not collected")
        return
    source = Path(results_directory) / INPUT_TABLE_FILE
    destination = target_dir / INPUT_TABLE_FILE
    if not source.is_file():
        _logger.warning(f"No {INPUT_TABLE_FILE} found in {results_directory}")
        destination.unlink(missing_ok=True)
    elif source.resolve() != destination.resolve():
        shutil.copyfile(source, destination)


def _write_combined_csvs(cpd_dirs: list[compound_dir.CpdDir], target_dir: Path) -> None:
    """Concatenate existing tables as text; remove combined outputs without sources."""
    summary_files = (COMBINED_SUMMARY_LONG_CSV, COMBINED_SUMMARY_WIDE_CSV)
    outputs = [
        (COMBINED_CONFORMER_CSV, lambda cpd_dir: cpd_dir.conformer_csv),
        (COMBINED_SUMMARY_LONG_CSV, lambda cpd_dir: cpd_dir.summary_csv),
        (COMBINED_SUMMARY_WIDE_CSV, lambda cpd_dir: cpd_dir.summary_wide_csv),
    ]
    for output_name, get_source in outputs:
        frames: list[pd.DataFrame] = []
        for cpd_dir in cpd_dirs:
            source = get_source(cpd_dir)
            if source.is_file() and source.stat().st_size > 0:
                df = pd.read_csv(source, dtype=str, keep_default_na=False, na_filter=False)
                df.insert(0, NAME_COLUMN, cpd_dir.cpd_name)
                frames.append(df)
            elif output_name in summary_files:
                _logger.warning(f"No local {source.name} in {cpd_dir.cpd_name}; run summarize")
        output_file = target_dir / output_name
        if frames:
            columns = list(dict.fromkeys(column for df in frames for column in df.columns))
            combined = pd.concat(
                [df.reindex(columns=columns, fill_value="") for df in frames], ignore_index=True
            )
            combined.to_csv(output_file, index=False)
        elif output_file.is_file():
            _logger.info(f"No source tables remain for {output_name}; removing previous output")
            output_file.unlink()
