"""Mocked tests for add_reference_conformers registration + entry point.

These verify that reference molecules are matched to their owning compound
directory and registered, and that ``main`` collects the input molecules and
forwards them. Molecule matching and file I/O are mocked, so nothing external
runs.

The epimer regression tests at the bottom use the public compound
L-histidine (CHEMBL17962) and its D-enantiomer: two stereoisomers that share a
single stereo-insensitive SMILES, reproducing the collision that dropped
references in the strain run.
"""

import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from context import create_homedir_tmp_path  # pylint: disable=import-error
from rdkit import Chem
from rdkit.Chem import AllChem

from qm_atlas.command_line.file_interface import compound_dir, input_file
from qm_atlas.command_line.pages import add_reference_conformers as page

ETHANOL_SMILES = "CCO"  # CHEMBL545
L_HISTIDINE_SMILES = "N[C@@H](Cc1cnc[nH]1)C(=O)O"  # L-histidine, CHEMBL17962
D_HISTIDINE_SMILES = "N[C@H](Cc1cnc[nH]1)C(=O)O"  # D-histidine (enantiomer of CHEMBL17962)
HISTIDINE_FLAT_SMILES = "NC(Cc1cnc[nH]1)C(=O)O"  # stereo stripped


def _ethanol_3d(name="ethanol"):
    mol = Chem.AddHs(Chem.MolFromSmiles(ETHANOL_SMILES))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    mol.SetProp("_Name", name)
    return mol


# ---------------------------------------------------------------------------
# register_reference_conformers
# ---------------------------------------------------------------------------


def _mock_cpd_dir(states):
    cpd_dir = MagicMock()
    cpd_dir.registry_handler.get_registry.return_value = {
        name: SimpleNamespace(smiles=smiles) for name, smiles in states.items()
    }
    return cpd_dir


def test_register_matches_single_owner_and_registers(monkeypatch, tmp_path):
    mol = _ethanol_3d()
    cpd_dir = _mock_cpd_dir({"ethanol": ETHANOL_SMILES})
    cpd_dir.add_reference_input.return_value = Path("ref.sdf")
    monkeypatch.setattr(page, "_find_cpd_dirs", lambda results_dir: [cpd_dir])

    page.register_reference_conformers(tmp_path, [mol])

    cpd_dir.add_reference_input.assert_called_once()
    _args, kwargs = cpd_dir.add_reference_input.call_args
    assert kwargs["conf_id"] == 0


def test_register_skips_when_no_match(monkeypatch, tmp_path):
    mol = _ethanol_3d()
    cpd_dir = _mock_cpd_dir({"ethane": "CC"})
    monkeypatch.setattr(page, "_find_cpd_dirs", lambda results_dir: [cpd_dir])

    page.register_reference_conformers(tmp_path, [mol])

    cpd_dir.add_reference_input.assert_not_called()


def test_register_skips_when_ambiguous(monkeypatch, tmp_path):
    mol = _ethanol_3d()
    cpd_a = _mock_cpd_dir({"ethanol": ETHANOL_SMILES})
    cpd_b = _mock_cpd_dir({"ethanol": ETHANOL_SMILES})
    monkeypatch.setattr(page, "_find_cpd_dirs", lambda results_dir: [cpd_a, cpd_b])

    page.register_reference_conformers(tmp_path, [mol])

    cpd_a.add_reference_input.assert_not_called()
    cpd_b.add_reference_input.assert_not_called()


def _register_smiles_state(cpd_dir, name, smiles):
    """Register a state from a SMILES string without needing 3D structures."""
    mol = Chem.MolFromSmiles(smiles)
    cpd_dir.registry_handler.register_state(
        name=name,
        smiles=compound_dir.canonical_smiles(mol),
        charge=Chem.GetFormalCharge(mol),
        input_file_path=cpd_dir.input_dir / f"{name}.sdf",
    )


def _histidine_3d(smiles, name):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    mol.SetProp("_Name", name)
    return mol


def test_reference_registers_to_exact_match_despite_epimer_sibling():
    """A reference with a perfect isomeric match is registered to its compound
    even when an epimer of the same 2D structure is a separate compound."""
    tmp_path = create_homedir_tmp_path()
    results = tmp_path / "results"
    dir_l = compound_dir.create_cpd_dir(results / "his_L", create_new=True)
    dir_d = compound_dir.create_cpd_dir(results / "his_D", create_new=True)
    _register_smiles_state(dir_l, "his_L", L_HISTIDINE_SMILES)
    _register_smiles_state(dir_d, "his_D", D_HISTIDINE_SMILES)

    page.register_reference_conformers(results, [_histidine_3d(L_HISTIDINE_SMILES, "his_L")])

    # Re-read from disk so the registry reflects the just-written reference.
    dir_l = compound_dir.create_cpd_dir(results / "his_L", create_new=False)
    dir_d = compound_dir.create_cpd_dir(results / "his_D", create_new=False)
    assert dir_l.get_reference_inputs("his_L")  # registered, not skipped
    assert not dir_d.get_reference_inputs("his_D")  # epimer sibling untouched

    shutil.rmtree(tmp_path)


def test_reference_falls_back_to_unique_compound_without_stereo():
    """With no exact match, a stereo-insensitive reference still registers to a
    constitutionally-unique compound directory."""
    tmp_path = create_homedir_tmp_path()
    results = tmp_path / "results"
    dir_l = compound_dir.create_cpd_dir(results / "his_L", create_new=True)
    _register_smiles_state(dir_l, "his_L", L_HISTIDINE_SMILES)

    page.register_reference_conformers(results, [_histidine_3d(HISTIDINE_FLAT_SMILES, "his_flat")])

    dir_l = compound_dir.create_cpd_dir(results / "his_L", create_new=False)
    assert dir_l.get_reference_inputs("his_L")

    shutil.rmtree(tmp_path)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def test_main_reads_inputs_and_registers(monkeypatch, tmp_path):
    sdf = tmp_path / "refs.sdf"
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(_ethanol_3d())
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    mols = [_ethanol_3d()]
    monkeypatch.setattr(page, "apply_software_config", lambda _p: None)
    monkeypatch.setattr(page, "setup_logging", lambda **_k: None)
    monkeypatch.setattr(page.input_file, "read_all_molecules", lambda files, cfg, **_kwargs: mols)
    registered = {}
    monkeypatch.setattr(
        page,
        "register_reference_conformers",
        lambda results_directory, reference_conformers, occurrences: registered.update(
            dir=results_directory, mols=reference_conformers
        ),
    )

    config = page.ReferenceConformersInputConfig(input_file=[sdf], results_directory=results_dir)
    page.main(config=config)

    assert registered["dir"] == results_dir
    assert registered["mols"] is mols


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_reference_name_selects_among_identical_states_of_one_compound():
    tmp_path = create_homedir_tmp_path()
    results = tmp_path / "results"
    cpd_dir = compound_dir.create_cpd_dir(results / "eth", create_new=True)
    _register_smiles_state(cpd_dir, "eth_x", ETHANOL_SMILES)
    _register_smiles_state(cpd_dir, "eth_y", ETHANOL_SMILES)
    occurrences = page.register_reference_conformers(
        results, [_ethanol_3d("eth_y"), _ethanol_3d("eth")]
    )
    assert [o.status for o in occurrences] == ["registered", "unmapped"]
    cpd_dir = compound_dir.create_cpd_dir(results / "eth")
    assert cpd_dir.get_reference_ids("eth_y") == ["eth_y_ref_0"]
    assert cpd_dir.get_reference_ids("eth_x") == []
    shutil.rmtree(tmp_path)


def test_direct_registration_disambiguates_by_normalized_name():
    tmp_path = create_homedir_tmp_path()
    results = tmp_path / "results"
    cpd_dir = compound_dir.create_cpd_dir(results / "eth", create_new=True)
    _register_smiles_state(cpd_dir, "eth_one", ETHANOL_SMILES)
    _register_smiles_state(cpd_dir, "eth_two", ETHANOL_SMILES)
    (occurrence,) = page.register_reference_conformers(results, [_ethanol_3d("eth one")])
    assert occurrence.original_name == "eth one"
    assert occurrence.normalized_name == "eth_one"
    assert (occurrence.state_name, occurrence.reference_id) == ("eth_one", "eth_one_ref_0")
    assert compound_dir.create_cpd_dir(results / "eth").get_reference_ids("eth_two") == []
    shutil.rmtree(tmp_path)


def _ethanol_2d(name):
    mol = Chem.AddHs(Chem.MolFromSmiles(ETHANOL_SMILES))
    mol.SetProp("_Name", name)
    return mol


@pytest.mark.parametrize("order", [("3d", "2d"), ("2d", "3d")])
def test_merged_reference_records_are_validated_individually(monkeypatch, order):
    tmp_path = create_homedir_tmp_path()
    results = tmp_path / "results"
    cpd_dir = compound_dir.create_cpd_dir(results / "eth", create_new=True)
    _register_smiles_state(cpd_dir, "eth", ETHANOL_SMILES)
    sdf = tmp_path / "refs.sdf"
    makers = {"3d": _ethanol_3d, "2d": _ethanol_2d}
    with Chem.SDWriter(str(sdf)) as writer:
        for kind in order:
            writer.write(makers[kind]("eth"))
    monkeypatch.setattr(page, "apply_software_config", lambda _p: None)
    monkeypatch.setattr(page, "setup_logging", lambda **_k: None)
    page.main(
        config=page.ReferenceConformersInputConfig(input_file=[sdf], results_directory=results)
    )
    table = pd.read_csv(results / input_file.INPUT_TABLE_FILE, dtype=str, keep_default_na=False)
    expected = {"3d": ("registered", "eth_ref_0"), "2d": ("rejected", "")}
    assert table["Status"].tolist() == [expected[kind][0] for kind in order]
    assert table["Reference_ID"].tolist() == [expected[kind][1] for kind in order]
    assert table["Source_Record"].tolist() == ["1", "2"]
    shutil.rmtree(tmp_path)


def test_reference_provenance_traces_each_merged_occurrence(monkeypatch):
    tmp_path = create_homedir_tmp_path()
    results = tmp_path / "results"
    for name in ("eth_a", "eth_b"):
        cpd_dir = compound_dir.create_cpd_dir(results / name, create_new=True)
        _register_smiles_state(cpd_dir, name, ETHANOL_SMILES)
    sdf = tmp_path / "refs.sdf"
    with Chem.SDWriter(str(sdf)) as writer:
        for name in ("eth_b", "eth_a", "other"):
            writer.write(_ethanol_3d(name))
    monkeypatch.setattr(page, "apply_software_config", lambda _p: None)
    monkeypatch.setattr(page, "setup_logging", lambda **_k: None)
    config = page.ReferenceConformersInputConfig(input_file=[sdf], results_directory=results)
    page.main(config=config)
    page.main(config=config)
    table = pd.read_csv(results / input_file.INPUT_TABLE_FILE, dtype=str, keep_default_na=False)
    assert table["Input_Kind"].tolist() == ["reference"] * 6
    assert table["Source_File"].tolist() == [str(sdf.resolve())] * 6
    assert table["Source_Record"].tolist() == ["1", "2", "3"] * 2
    assert table["Original_Name"].tolist() == ["eth_b", "eth_a", "other"] * 2
    assert table["Compound_Directory"].tolist() == ["eth_b", "eth_a", ""] * 2
    assert table["Reference_ID"].tolist() == [
        "eth_b_ref_0",
        "eth_a_ref_0",
        "",
        "eth_b_ref_1",
        "eth_a_ref_1",
        "",
    ]
    assert table["Status"].tolist() == ["registered", "registered", "unmapped"] * 2
    assert "eth_a/eth_a" in table["Error"][2]
    ref_file = compound_dir.create_cpd_dir(results / "eth_a").get_reference_input(
        "eth_a", "eth_a_ref_0"
    )
    ref_mol = next(iter(Chem.SDMolSupplier(str(ref_file), removeHs=False)))
    assert ref_mol.GetProp(compound_dir.INPUT_NAME_PROPERTY) == "eth_a"
    shutil.rmtree(tmp_path)
