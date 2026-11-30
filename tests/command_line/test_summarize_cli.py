"""Offline tests for compound-local summaries."""

import logging

import pandas as pd
import pytest
from pydantic import ValidationError

from qm_atlas.command_line.base_config import CalculationInput
from qm_atlas.command_line.file_interface import compound_dir
from qm_atlas.command_line.file_interface.compound_dir import PkaInfo
from qm_atlas.command_line.pages import summarize
from qm_atlas.command_line.pages.summarize import (
    PkaSelection,
    PropertySelection,
    ReferenceSelection,
    StateSelection,
    SummarizeInterfaceConfig,
    SummaryOptions,
)
from qm_atlas.tasks.common import ScalarProperty

NAN = compound_dir.PROPERTY_NAN_TEXT


@pytest.fixture
def cpd_dir(tmp_path):
    cpd_path = tmp_path / "results" / "mol"
    cpd = compound_dir.create_cpd_dir(cpd_path, create_new=True)
    reg = cpd.registry_handler
    reg.register_state("mol", "O=C(O)c1ccccc1", 0, cpd_path / "input" / "mol.sdf")
    reg.register_state("mol_A", "O=C([O-])c1ccccc1", -1, cpd_path / "input" / "mol_A.sdf")
    reg.add_reference_input("mol")
    reg.add_reference_input("mol")
    cpd.add_properties_to_molecule_csv("mol", {"cosmo_logp": ScalarProperty(2.1)})
    cpd.add_properties_to_molecule_csv("mol_A", {"cosmo_logp": ScalarProperty(1.0)})
    cpd.add_properties_to_molecule_csv("mol", {"strain": ScalarProperty(3.2)}, "mol_ref_0")
    cpd.add_properties_to_molecule_csv(
        "mol", {"strain": ScalarProperty(float("nan"))}, "mol_ref_1"
    )
    cpd.add_pka_info(PkaInfo("ACID", 10.0, "cosmo", parent_states=["mol"], child_states=["mol_A"]))
    cpd.add_pka_info(
        PkaInfo("ACID", 4.2, "cosmo", parent_states=["mol_B"], child_states=["mol_A"])
    )
    cpd.add_pka_info(
        PkaInfo("ACID", float("nan"), "moka", parent_states=["mol"], child_states=["mol_A"])
    )
    cpd.add_pka_info(PkaInfo("BASE", 2.5, "moka", parent_states=["mol"], child_states=["mol_BH"]))
    return cpd


def _config(cpd):
    return SummarizeInterfaceConfig(input=CalculationInput(results_directory=cpd.dir.parent))


def _long_rows(cpd):
    return compound_dir.read_property_table(
        cpd.dir / compound_dir.CSV_SUMMARY_LONG_FILE
    ).values.tolist()


def _wide_row(cpd):
    wide = pd.read_csv(
        cpd.dir / compound_dir.CSV_SUMMARY_WIDE_FILE, dtype=str, keep_default_na=False
    )
    assert len(wide) == 1
    return wide.iloc[0].to_dict()


def test_default_summaries(cpd_dir):
    summarize.main(config=_config(cpd_dir))
    assert (cpd_dir.dir / "summary.csv").is_file()
    assert (cpd_dir.dir / "summary_wide.csv").is_file()
    assert _long_rows(cpd_dir) == [
        ["mol", "", "cosmo_logp", "2.1"],
        ["mol", "mol_ref_0", "strain", "3.2"],
        ["mol", "mol_ref_1", "strain", NAN],
        ["mol_A", "", "cosmo_logp", "1.0"],
    ]
    assert _wide_row(cpd_dir) == {
        "mol.cosmo_logp": "2.1",
        "mol_A.cosmo_logp": "1.0",
        "mol.reference.strain": "3.2 | NaN",
        "mol.reference.strain.ids": "mol_ref_0 | mol_ref_1",
        "cosmo acidic pKa 1": "4.2",
        "cosmo acidic pKa 1 states": "mol_B -> mol_A",
        "cosmo acidic pKa 2": "10.0",
        "cosmo acidic pKa 2 states": "mol -> mol_A",
        "moka basic pKa 1": "2.5",
        "moka basic pKa 1 states": "mol -> mol_BH",
    }


def test_filters_combine_and_requested_values_default_to_nan(cpd_dir, caplog):
    options = SummaryOptions(
        states=StateSelection(charges=[0]),
        properties=PropertySelection(names=["cosmo_logp", "absent"]),
        references=ReferenceSelection(ids=["mol_ref_1", "unknown_ref"]),
        pka=PkaSelection(methods=["cosmo"]),
    )
    with caplog.at_level(logging.WARNING):
        summarize.run_job(cpd_dir, options)
    assert "unknown_ref" in caplog.text
    assert _long_rows(cpd_dir) == [
        ["mol", "", "cosmo_logp", "2.1"],
        ["mol", "", "absent", NAN],
        ["mol", "mol_ref_1", "cosmo_logp", NAN],
        ["mol", "mol_ref_1", "absent", NAN],
    ]
    wide = _wide_row(cpd_dir)
    assert wide["mol.reference.absent"] == NAN
    assert wide["mol.reference.absent.ids"] == "mol_ref_1"
    assert not any(column.startswith(("mol_A.", "moka")) for column in wide)
    assert wide["cosmo acidic pKa 2 states"] == "mol -> mol_A"


def test_empty_selection_keeps_pkas_then_removes_stale_wide_summary(cpd_dir):
    summarize.run_job(cpd_dir, SummaryOptions(properties=PropertySelection(names=[])))
    assert _long_rows(cpd_dir) == []
    assert all("pKa" in column for column in _wide_row(cpd_dir))
    summarize.run_job(
        cpd_dir,
        SummaryOptions(properties=PropertySelection(names=[]), pka=PkaSelection(include=False)),
    )
    header = (cpd_dir.dir / compound_dir.CSV_SUMMARY_LONG_FILE).read_text().strip()
    assert header == ",".join(compound_dir.PROPERTY_TABLE_COLUMNS)
    assert not (cpd_dir.dir / compound_dir.CSV_SUMMARY_WIDE_FILE).exists()


def test_options_reject_unknown_fields():
    with pytest.raises(ValidationError):
        SummaryOptions.model_validate({"states": {"names": ["mol"]}})


def test_failed_compound_exits_with_failure(cpd_dir):
    cpd_dir.molecule_csv.write_text("State_Name,Value\nmol,1\n")
    with pytest.raises(SystemExit):
        summarize.main(config=_config(cpd_dir))


def test_pka_transition_identifiers_are_preserved(tmp_path):
    cpd = compound_dir.create_cpd_dir(tmp_path / "mol", create_new=True)
    cpd.add_pka_info(PkaInfo("ACID", 4.0, "cosmo", parent_states=["007"], child_states=["NA"]))
    cpd.add_pka_info(PkaInfo("BASE", 2.0, "cosmo", parent_states=["007"], child_states=["NA"]))
    cpd.add_pka_info(PkaInfo("ACID", 5.0, "cosmo", parent_states=["007"], child_states=["NA"]))
    summarize.run_job(cpd, SummaryOptions())
    wide = _wide_row(cpd)
    assert wide["cosmo acidic pKa 1"] == "5.0"
    assert wide["cosmo acidic pKa 1 states"] == "007 -> NA"
    assert wide["cosmo basic pKa 1 states"] == "007 -> NA"
    assert "cosmo acidic pKa 2" not in wide
