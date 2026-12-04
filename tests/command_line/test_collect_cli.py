"""Tests for the collect CLI module."""

import shutil
from zipfile import ZipFile

import pandas as pd
import pytest
from conftest import RESOURCES  # pylint: disable=import-error
from context import create_homedir_tmp_path  # pylint: disable=import-error
from rdkit import Chem

from qm_atlas.command_line.base_config import CalculationInput
from qm_atlas.command_line.file_interface import collect_output, compound_dir
from qm_atlas.command_line.file_interface.input_file import INPUT_TABLE_FILE
from qm_atlas.command_line.pages import collect
from qm_atlas.command_line.pages.collect import CollectInterfaceConfig, main
from qm_atlas.tasks.common import ScalarProperty

GLYCINE_RESOURCE = RESOURCES / "cpd_dir_example" / "glycine"


@pytest.fixture
def results_dir():
    """Copy the glycine compound directory into a fresh results directory."""
    tmp_path = create_homedir_tmp_path()
    results_directory = tmp_path / "results"
    results_directory.mkdir(parents=True, exist_ok=True)
    shutil.copytree(GLYCINE_RESOURCE, results_directory / "glycine")
    yield results_directory
    shutil.rmtree(tmp_path, ignore_errors=True)


def _count_mols(sdf_file):
    with Chem.SDMolSupplier(str(sdf_file), removeHs=False) as supplier:
        return sum(1 for mol in supplier if mol is not None)


def test_collect_help_describes_output_layout(capsys):
    with pytest.raises(SystemExit) as result:
        collect.load_config(["--help"])
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    assert "    collected_results/\n        <state>.sdf" in help_text
    assert "<compound>_properties.csv" in help_text
    assert "summary.csv" in help_text
    assert "summary_wide.csv" in help_text
    assert "all_properties.csv" not in help_text
    assert "input_table.csv" in help_text
    assert "Run summarize before collect" in help_text


def test_collect_default_output_directory(results_dir):
    config = CollectInterfaceConfig(input=CalculationInput(results_directory=results_dir))
    main(config=config)

    collected = results_dir / collect_output.OUTPUT_DIR_NAME
    assert collected.is_dir()

    merged_sdf = collected / "glycine.sdf"
    assert merged_sdf.is_file()

    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    assert _count_mols(merged_sdf) == len(cpd_dir.get_result_files("glycine"))


def test_collect_copies_bookkeeping_and_cosmo(results_dir):
    config = CollectInterfaceConfig(input=CalculationInput(results_directory=results_dir))
    main(config=config)

    collected = results_dir / collect_output.OUTPUT_DIR_NAME

    # CSV bookkeeping files that exist in the resource are copied verbatim.
    assert (collected / "glycine_properties.csv").is_file()
    assert (collected / "glycine_conformer_properties.csv").is_file()

    # COSMO files are gathered into a per-state zip archive.
    cosmo_zip = collected / "glycine_cosmo.zip"
    assert cosmo_zip.is_file()
    with ZipFile(cosmo_zip) as zf:
        names = zf.namelist()
    assert names, "COSMO archive should not be empty"
    assert all(name.endswith(".cosmo") for name in names)


def test_collect_combined_csvs(results_dir):
    config = CollectInterfaceConfig(input=CalculationInput(results_directory=results_dir))
    main(config=config)

    collected = results_dir / collect_output.OUTPUT_DIR_NAME
    assert not (collected / "all_properties.csv").exists()
    conformer_df = _read_text(collected / collect_output.COMBINED_CONFORMER_CSV)
    assert conformer_df.columns[0] == collect_output.NAME_COLUMN
    assert (conformer_df[collect_output.NAME_COLUMN] == "glycine").all()
    assert not any("SMILES" in column for column in conformer_df.columns)
    assert not (collected / compound_dir.CSV_SUMMARY_WIDE_FILE).exists()


def _read_text(csv_file):
    return pd.read_csv(csv_file, dtype=str, keep_default_na=False)


def test_collect_concatenates_saved_summaries_and_removes_stale_outputs(results_dir):
    long_csv, wide_csv = "summary.csv", "summary_wide.csv"
    glycine = compound_dir.create_cpd_dir(results_dir / "glycine")
    long_header = ",".join(compound_dir.PROPERTY_TABLE_COLUMNS)
    glycine.summary_csv.write_text(
        f"{long_header}\nglycine,,cosmo_logp,-1.1\nglycine,glycine_ref_0,strain,NaN\n"
    )
    glycine.summary_wide_csv.write_text(
        "state_N_cosmo_logp,state_N_reference_1_strain\n-1.1,NaN\n"
    )
    # Only <compound>_summary*.csv are collected; unprefixed local files are ignored.
    (glycine.dir / long_csv).write_text(f"{long_header}\nglycine,,stale,1.0\n")
    empty = compound_dir.create_cpd_dir(results_dir / "empty", create_new=True)
    empty.registry_handler.register_state("empty", "C", 0, empty.input_dir / "empty.sdf")
    empty.add_properties_to_molecule_csv("empty", {"x": ScalarProperty(float("nan"))})
    empty.summary_wide_csv.write_text("state_N_x\nNaN\n")
    (results_dir / INPUT_TABLE_FILE).write_text("Input_Kind,Reference_ID\nreference,007\n")
    config = CollectInterfaceConfig(input=CalculationInput(results_directory=results_dir))
    main(config=config)
    collected = results_dir / collect_output.OUTPUT_DIR_NAME
    long_df = _read_text(collected / long_csv)
    assert list(long_df.columns) == [
        collect_output.NAME_COLUMN,
        *compound_dir.PROPERTY_TABLE_COLUMNS,
    ]
    assert long_df["Name"].tolist() == ["glycine", "glycine"]
    assert long_df["Reference_ID"].tolist() == ["", "glycine_ref_0"]
    assert long_df["Property_Value"].tolist() == ["-1.1", "NaN"]
    wide_df = _read_text(collected / wide_csv).set_index("Name")
    assert set(wide_df.columns) == {
        "state_N_cosmo_logp",
        "state_N_reference_1_strain",
        "state_N_x",
    }
    assert wide_df.loc["glycine", "state_N_reference_1_strain"] == "NaN"
    assert wide_df.loc["glycine", "state_N_x"] == ""
    assert wide_df.loc["empty", "state_N_x"] == "NaN"
    assert wide_df.loc["empty", "state_N_cosmo_logp"] == ""
    assert not (collected / "all_properties.csv").exists()
    assert (collected / "empty_properties.csv").is_file()
    assert _read_text(collected / INPUT_TABLE_FILE)["Reference_ID"].tolist() == ["007"]
    for cpd in (glycine, empty):
        for summary in (cpd.summary_csv, cpd.summary_wide_csv):
            summary.unlink(missing_ok=True)
    (results_dir / INPUT_TABLE_FILE).unlink()
    main(config=config)
    assert not (collected / long_csv).exists()
    assert not (collected / wide_csv).exists()
    assert not (collected / INPUT_TABLE_FILE).exists()
    assert (collected / "glycine_properties.csv").is_file()
    shutil.rmtree(glycine.dir)
    shutil.rmtree(empty.dir)
    main(config=config)
    assert not (collected / collect_output.COMBINED_CONFORMER_CSV).exists()


def test_collect_rejects_cross_compound_output_collision(results_dir):
    shutil.copytree(results_dir / "glycine", results_dir / "glycine_copy")
    collected = results_dir / collect_output.OUTPUT_DIR_NAME
    collected.mkdir()
    (collected / "glycine.sdf").write_text("previous")
    config = CollectInterfaceConfig(input=CalculationInput(results_directory=results_dir))
    with pytest.raises(ValueError, match="glycine.sdf"):
        main(config=config)
    assert (collected / "glycine.sdf").read_text() == "previous"


def test_collect_rejects_same_basename_and_reserved_output_names(results_dir):
    other = results_dir.parent / "other_root" / "glycine"
    shutil.copytree(GLYCINE_RESOURCE, other)
    target = results_dir.parent / "collected"
    same_basename = [
        compound_dir.create_cpd_dir(results_dir / "glycine"),
        compound_dir.create_cpd_dir(other),
    ]
    with pytest.raises(ValueError, match="glycine.sdf"):
        collect_output.collect_files(same_basename, target)
    reserved = compound_dir.create_cpd_dir(results_dir / "all", create_new=True)
    reserved.registry_handler.register_state("all", "C", 0, reserved.input_dir / "all.sdf")
    reserved.conformer_csv.write_text("Conformation,x\nall_c0,1.0\n")
    with pytest.raises(ValueError, match=collect_output.COMBINED_CONFORMER_CSV):
        collect_output.collect_files([reserved], target)
    assert not target.exists()


def test_collect_custom_output_directory(results_dir):
    target = results_dir.parent / "my_collected"
    config = CollectInterfaceConfig(
        input=CalculationInput(results_directory=results_dir),
        output_directory=target,
    )
    main(config=config)

    assert target.is_dir()
    assert (target / "glycine.sdf").is_file()


def test_collect_use_v2000(results_dir):
    target = results_dir.parent / "v2000_collected"
    config = CollectInterfaceConfig(
        input=CalculationInput(results_directory=results_dir),
        output_directory=target,
        use_v2000=True,
    )
    main(config=config)

    content = (target / "glycine.sdf").read_text()
    # V2000 connection-table files do not carry the V3000 marker.
    assert "V3000" not in content


def test_config_roundtrip(config_roundtrip, tmp_path):
    """Collect options round-trip with a custom output dir and V2000 output."""
    out_dir = tmp_path / "collected"
    _cfg, dump = config_roundtrip(
        collect.load_config,
        {"output_directory": str(out_dir), "use_v2000": True},
    )
    assert dump["use_v2000"] is True
    assert dump["output_directory"] == str(out_dir)
