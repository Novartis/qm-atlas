"""Offline tests for compound-local summaries."""

import logging

import pandas as pd
import pytest
from pydantic import ValidationError
from rdkit import Chem

from qm_atlas.command_line.base_config import CalculationInput
from qm_atlas.command_line.file_interface import collect_output, compound_dir
from qm_atlas.command_line.file_interface.compound_dir import PkaInfo
from qm_atlas.command_line.pages import summarize
from qm_atlas.command_line.pages.summarize import (
    ChargeGroupSelection,
    PkaSelection,
    PropertySelection,
    ReferenceSelection,
    StateSelection,
    SummarizeInterfaceConfig,
    SummaryOptions,
)
from qm_atlas.tasks.common import (
    AtomBasedProperty,
    BondBasedProperty,
    ScalarProperty,
    StringProperty,
    TensorProperty,
)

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
    return compound_dir.read_property_table(cpd.summary_csv).values.tolist()


def _wide_row(cpd):
    wide = pd.read_csv(cpd.summary_wide_csv, dtype=str, keep_default_na=False)
    assert len(wide) == 1
    return wide.iloc[0].to_dict()


def test_default_summaries(cpd_dir):
    summarize.main(config=_config(cpd_dir))
    assert (cpd_dir.dir / "mol_summary.csv").is_file()
    assert (cpd_dir.dir / "mol_summary_wide.csv").is_file()
    assert not (cpd_dir.dir / "summary.csv").exists()
    assert _long_rows(cpd_dir) == [
        ["mol", "", "cosmo_logp", "2.1"],
        ["mol", "mol_ref_0", "strain", "3.2"],
        ["mol", "mol_ref_1", "strain", NAN],
        ["mol_A", "", "cosmo_logp", "1.0"],
    ]
    assert _wide_row(cpd_dir) == {
        "state_N_cosmo_logp": "2.1",
        "state_N.states": "mol",
        "state_N_reference_1_strain": "3.2",
        "state_N_reference_1.ids": "mol_ref_0",
        "state_N_reference_2_strain": NAN,
        "state_N_reference_2.ids": "mol_ref_1",
        "state_A_cosmo_logp": "1.0",
        "state_A.states": "mol_A",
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
    # Reference columns keep their registry number when other references are filtered out.
    assert wide["state_N_reference_2_absent"] == NAN
    assert wide["state_N_reference_2.ids"] == "mol_ref_1"
    assert "state_N_reference_1.ids" not in wide
    assert not any(column.startswith(("state_A", "moka")) for column in wide)
    assert wide["cosmo acidic pKa 2 states"] == "mol -> mol_A"


def test_empty_selection_keeps_pkas_then_removes_stale_wide_summary(cpd_dir):
    summarize.run_job(cpd_dir, SummaryOptions(properties=PropertySelection(names=[])))
    assert _long_rows(cpd_dir) == []
    assert all("pKa" in column for column in _wide_row(cpd_dir))
    summarize.run_job(
        cpd_dir,
        SummaryOptions(properties=PropertySelection(names=[]), pka=PkaSelection(include=False)),
    )
    header = cpd_dir.summary_csv.read_text().strip()
    assert header == ",".join(compound_dir.PROPERTY_TABLE_COLUMNS)
    assert not cpd_dir.summary_wide_csv.exists()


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


GROUP_OPTIONS = SummaryOptions(
    charge_groups=ChargeGroupSelection(properties=["ensemble_cosmo_logp"])
)


def _register(cpd, states):
    for name, smiles in states.items():
        charge = Chem.GetFormalCharge(Chem.MolFromSmiles(smiles))
        cpd.registry_handler.register_state(name, smiles, charge, cpd.input_dir / f"{name}.sdf")


def test_batch_wide_columns_share_roles_and_charge_groups(tmp_path):
    """Compounds with one or several charge-0 states share all wide columns."""
    results = tmp_path / "results"
    gly = compound_dir.create_cpd_dir(results / "glycine", create_new=True)
    _register(
        gly,
        {
            "glycine": "NCC(=O)O",
            "glycine_ZH": "[NH3+]CC(=O)[O-]",
            "glycine_A": "NCC(=O)[O-]",
            "glycine_BH": "[NH3+]CC(=O)O",
        },
    )
    for state, value in [("glycine", -1.0), ("glycine_ZH", -3.0), ("glycine_A", -4.0)]:
        gly.add_properties_to_molecule_csv(state, {"cosmo_logp": ScalarProperty(value)})
    gly.add_properties_to_molecule_csv(
        ["glycine_ZH", "glycine"], {"ensemble_cosmo_logp": ScalarProperty(-2.5)}
    )
    gly.add_properties_to_molecule_csv("glycine_BH", {"cosmo_logp": ScalarProperty(float("nan"))})
    benz = compound_dir.create_cpd_dir(results / "benz", create_new=True)
    _register(benz, {"benz": "O=C(O)c1ccccc1", "benz_A": "O=C([O-])c1ccccc1"})
    benz.add_properties_to_molecule_csv("benz", {"cosmo_logp": ScalarProperty(1.9)})
    benz.add_properties_to_molecule_csv(["benz"], {"ensemble_cosmo_logp": ScalarProperty(1.9)})

    config = SummarizeInterfaceConfig(
        input=CalculationInput(results_directory=results), summary_options=GROUP_OPTIONS
    )
    summarize.main(config=config)
    assert ["glycine | glycine_ZH", "", "ensemble_cosmo_logp", "-2.5"] in _long_rows(gly)
    assert ["benz", "", "ensemble_cosmo_logp", "1.9"] in _long_rows(benz)

    collect_output.collect_files([gly, benz], results / "collected")
    wide = pd.read_csv(
        results / "collected" / "summary_wide.csv", dtype=str, keep_default_na=False
    ).set_index("Name")
    assert not any("gly" in column or "benz" in column for column in wide.columns)
    assert wide.loc["glycine", "ensemble_cosmo_logp"] == "-2.5"
    assert wide.loc["glycine", "ensemble_cosmo_logp.states"] == "glycine | glycine_ZH"
    assert wide.loc["benz", "ensemble_cosmo_logp"] == "1.9"
    assert wide.loc["benz", "ensemble_cosmo_logp.states"] == "benz"
    assert "state_N_ensemble_cosmo_logp" not in wide.columns
    assert wide.loc["glycine", ["state_N_cosmo_logp", "state_ZH_cosmo_logp"]].tolist() == [
        "-1.0",
        "-3.0",
    ]
    assert wide.loc["glycine", "state_BH_cosmo_logp"] == NAN
    assert wide.loc["benz", "state_N_cosmo_logp"] == "1.9"
    # Missing states of one compound stay empty, not NaN.
    assert wide.loc["benz", "state_ZH_cosmo_logp"] == ""
    assert wide.loc["benz", "state_ZH.states"] == ""


def test_duplicate_roles_are_numbered_and_charge_groups_qualified(tmp_path):
    cpd = compound_dir.create_cpd_dir(tmp_path / "acid", create_new=True)
    _register(cpd, {"zeta": "CC(=O)[O-]", "alpha": "[CH2-]C(=O)O", "acid": "CC(=O)O"})
    cpd.add_properties_to_molecule_csv("zeta", {"x": ScalarProperty(1.0)})
    cpd.add_properties_to_molecule_csv("alpha", {"x": ScalarProperty(2.0)})
    cpd.add_properties_to_molecule_csv(
        ["zeta", "alpha"], {"ensemble_cosmo_logp": ScalarProperty(0.5)}
    )
    summarize.run_job(cpd, GROUP_OPTIONS)
    wide = _wide_row(cpd)
    assert wide["state_A_x"] == "2.0"
    assert wide["state_A.states"] == "alpha"
    assert wide["state_A2_x"] == "1.0"
    assert wide["state_A2.states"] == "zeta"
    assert wide["charge_-1_ensemble_cosmo_logp"] == "0.5"
    assert wide["charge_-1_ensemble_cosmo_logp.states"] == "alpha | zeta"
    assert "ensemble_cosmo_logp" not in wide


def test_unlisted_group_property_warns_and_stale_groups_are_skipped(tmp_path, caplog):
    cpd = compound_dir.create_cpd_dir(tmp_path / "gly", create_new=True)
    _register(cpd, {"gly": "NCC(=O)O", "gly_ZH": "[NH3+]CC(=O)[O-]"})
    cpd.add_properties_to_molecule_csv(["gly", "gly_ZH"], {"logp_ens": ScalarProperty(0.1)})
    _register(cpd, {"gly_2": "NCC(=O)O"})
    cpd.add_properties_to_molecule_csv(
        ["gly", "gly_2", "gly_ZH"], {"logp_ens": ScalarProperty(0.2)}
    )
    with caplog.at_level(logging.WARNING):
        summarize.run_job(cpd, SummaryOptions())
    assert "Skipping stored state group 'gly | gly_ZH'" in caplog.text
    assert "not listed in summary_options.charge_groups.properties" in caplog.text
    wide = _wide_row(cpd)
    assert wide["logp_ens"] == "0.2"
    assert wide["logp_ens.states"] == "gly | gly_2 | gly_ZH"


def test_roles_separate_bond_local_charges_from_zwitterions(tmp_path):
    cpd = compound_dir.create_cpd_dir(tmp_path / "nitro", create_new=True)
    _register(
        cpd,
        {
            "nitrobenzene": "O=[N+]([O-])c1ccccc1",
            "nitro_aa_ZH": "[NH3+]C(Cc1ccc(cc1)[N+](=O)[O-])C(=O)[O-]",
            "nitro_aa": "NC(Cc1ccc(cc1)[N+](=O)[O-])C(=O)O",
            "glycine_ZH": "[NH3+]CC(=O)[O-]",
            # A doubly charged center paired with two bonded counter charges.
            "sulfone": "C[S+2]([O-])([O-])C",
        },
    )
    assert summarize._state_roles(cpd.registry_handler.get_registry()) == {
        "glycine_ZH": "ZH",
        "nitro_aa_ZH": "ZH2",
        "nitro_aa": "N",
        "nitrobenzene": "N2",
        "sulfone": "N3",
    }


def test_wide_summary_splits_arrays_into_scalar_cells(tmp_path):
    cpd = compound_dir.create_cpd_dir(tmp_path / "mol", create_new=True)
    _register(cpd, {"mol": "CCO"})
    cpd.add_properties_to_molecule_csv(
        "mol",
        {
            "vec_mean": TensorProperty([1.0, 2.0, 3.0]),
            "matrix_mean": TensorProperty([[1.0, 2.0], [3.0, float("nan")]]),
            "charge_mean": AtomBasedProperty([0.1, -0.2]),
            "bond_order": BondBasedProperty({(1, 0): 1.5}),
            "label": StringProperty("[NH3+]CC(=O)[O-]"),
        },
    )
    summarize.run_job(cpd, SummaryOptions(pka=PkaSelection(include=False)))
    assert _wide_row(cpd) == {
        "state_N_vec_mean_0": "1.0",
        "state_N.states": "mol",
        "state_N_vec_mean_1": "2.0",
        "state_N_vec_mean_2": "3.0",
        "state_N_matrix_mean_0_0": "1.0",
        "state_N_matrix_mean_0_1": "2.0",
        "state_N_matrix_mean_1_0": "3.0",
        "state_N_matrix_mean_1_1": NAN,
        "state_N_charge_mean_0": "0.1",
        "state_N_charge_mean_1": "-0.2",
        "state_N_bond_order_0-1": "1.5",
        "state_N_label": "[NH3+]CC(=O)[O-]",
    }
    # The long summary keeps the serialized values.
    assert ["mol", "", "vec_mean", "[1.0, 2.0, 3.0]"] in _long_rows(cpd)


@pytest.mark.parametrize(
    "state_name, reference_id",
    [("mol | mol_A", "not_a_reference"), ("mol_A | mol", ""), ("mol |mol_A", "")],
)
def test_malformed_group_rows_fail_without_replacing_summaries(cpd_dir, state_name, reference_id):
    summarize.main(config=_config(cpd_dir))
    long_before = cpd_dir.summary_csv.read_text()
    wide_before = cpd_dir.summary_wide_csv.read_text()
    table = compound_dir.read_property_table(cpd_dir.molecule_csv)
    table.loc[len(table)] = [state_name, reference_id, "ensemble_cosmo_logp", "1.0"]
    compound_dir.write_property_table(table, cpd_dir.molecule_csv)

    with pytest.raises(ValueError, match="state group"):
        summarize.run_job(cpd_dir, SummaryOptions())
    with pytest.raises(SystemExit):
        summarize.main(config=_config(cpd_dir))
    assert cpd_dir.summary_csv.read_text() == long_before
    assert cpd_dir.summary_wide_csv.read_text() == wide_before
