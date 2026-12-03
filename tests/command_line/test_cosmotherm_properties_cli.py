"""Tests for the cosmotherm_properties CLI page (config round-trip and offline runs)."""

import logging
from unittest.mock import MagicMock

import pandas as pd
import pytest
from pydantic import ValidationError
from rdkit import Chem
from rdkit.Chem import AllChem

from qm_atlas.command_line.base_config import CalculationInput
from qm_atlas.command_line.file_interface import submission_files
from qm_atlas.command_line.file_interface.compound_dir import create_cpd_dir
from qm_atlas.command_line.pages import cosmotherm_properties
from qm_atlas.command_line.pages.cosmotherm_properties import (
    CosmoPropertyInterfaceConfig,
    CosmoPropertyOptions,
)
from qm_atlas.command_line.utils import check_results
from qm_atlas.tasks.common import ScalarProperty


def test_config_roundtrip_all_backends(config_roundtrip):
    """All four COSMO task backends with non-default options round-trip."""
    _cfg, dump = config_roundtrip(
        cosmotherm_properties.load_config,
        {
            "cosmo_property_options": {
                "calculation_tasks": [
                    {"backend": "cosmo_logp", "is_woctanol": False},
                    {"backend": "cosmo_delta_g", "solvent_name": "methanol"},
                    {"backend": "cosmo_descriptors", "solvent_name": "chcl3", "level": "bp-tzvp"},
                    {"backend": "cosmo_psa", "smoothen": False, "on_charges": True},
                ]
            }
        },
    )
    tasks = dump["cosmo_property_options"]["calculation_tasks"]
    assert [t["backend"] for t in tasks] == [
        "cosmo_logp",
        "cosmo_delta_g",
        "cosmo_descriptors",
        "cosmo_psa",
    ]


def test_config_roundtrip_custom_prefix(config_roundtrip):
    """A custom property prefix survives the round-trip."""
    _cfg, dump = config_roundtrip(
        cosmotherm_properties.load_config,
        {
            "cosmo_property_options": {
                "calculation_tasks": [
                    {"backend": "cosmo_delta_g", "solvent_name": "self", "property_prefix": "dg_"},
                ]
            }
        },
    )
    (task,) = dump["cosmo_property_options"]["calculation_tasks"]
    assert task["solvent_name"] == "self"
    assert task["property_prefix"] == "dg_"


def test_config_roundtrip_states_and_group_by(config_roundtrip):
    cfg, dump = config_roundtrip(
        cosmotherm_properties.load_config,
        {
            "cosmo_property_options": {
                "states": {"charges": [0]},
                "group_by": "charge",
                "calculation_tasks": [{"backend": "cosmo_logp", "property_prefix": "ensemble_"}],
            }
        },
    )
    options = dump["cosmo_property_options"]
    assert options["states"] == {"charges": [0]}
    assert options["group_by"] == "charge"
    (task,) = cfg.cosmo_property_options.calculation_tasks
    assert list(task.get_property_names().values()) == ["ensemble_cosmo_logp"]


def test_options_default_to_all_states_and_reject_unknown_group_by():
    options = CosmoPropertyOptions()
    assert options.states.charges is None
    assert options.group_by == "state"
    with pytest.raises(ValidationError):
        CosmoPropertyOptions(group_by="tautomer")


# ---------------------------------------------------------------------------
# Offline runs: run_cosmo_calculation is replaced, so no COSMOtherm is needed.
# ---------------------------------------------------------------------------

LOGP_TASK = {"backend": "cosmo_logp", "property_prefix": "ensemble_"}
DESCRIPTOR_TASK = {"backend": "cosmo_descriptors", "solvent_name": "water"}
DESCRIPTOR = "cosmo_water_E_COSMO+dE+Mu"


def _add_state(cpd, name, smiles, n_conformers):
    mol = Chem.MolFromSmiles(smiles)
    input_file = cpd.input_dir / f"{name}.sdf"
    cpd.registry_handler.register_state(name, smiles, Chem.GetFormalCharge(mol), input_file)
    for idx in range(n_conformers):
        mol3d = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol3d, randomSeed=idx + 1)
        result_sdf = cpd.results_dir / f"{name}_c{idx}.sdf"
        with Chem.SDWriter(str(result_sdf)) as writer:
            writer.write(mol3d)
        result_sdf.with_suffix(".cosmo").write_text("fake cosmo\n")
        cpd.registry_handler.add_result_files(name, [result_sdf])


def _make_glycine(results_dir, name="gly"):
    cpd = create_cpd_dir(results_dir / name, create_new=True)
    _add_state(cpd, f"{name}_ZH", "[NH3+]CC(=O)[O-]", 1)
    _add_state(cpd, name, "NCC(=O)O", 2)
    _add_state(cpd, f"{name}_A", "NCC(=O)[O-]", 1)
    return cpd


def _fake_calculation(calls):
    def run_cosmo_calculation(conformer_cosmo_files, config):
        calls.append((config.backend, [path.stem for path in conformer_cosmo_files]))
        if config.backend == "cosmo_descriptors":
            return [
                {name: ScalarProperty(float(idx)) for name in config.get_property_names().values()}
                for idx, _path in enumerate(conformer_cosmo_files)
            ]
        return {
            name: ScalarProperty(float(len(conformer_cosmo_files)))
            for name in config.get_property_names().values()
        }

    return run_cosmo_calculation


def _config(results_dir, tasks, **options):
    return CosmoPropertyInterfaceConfig(
        input=CalculationInput(results_directory=results_dir),
        cosmo_property_options={"calculation_tasks": tasks, **options},
    )


def test_charge_group_pools_selected_states_into_one_ensemble(tmp_path, monkeypatch):
    results = tmp_path / "results"
    cpd = _make_glycine(results)
    calls = []
    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties,
        "run_cosmo_calculation",
        _fake_calculation(calls),
    )
    config = _config(
        results, [LOGP_TASK, DESCRIPTOR_TASK], states={"charges": [0]}, group_by="charge"
    )
    (worker_path,) = cosmotherm_properties.get_worker_paths(config)
    cosmotherm_properties.run_local(config)
    cosmotherm_properties.run_local(config)

    pooled = ["gly_c0", "gly_c1", "gly_ZH_c0"]
    assert calls == [("cosmo_logp", pooled), ("cosmo_descriptors", pooled)] * 2
    assert cpd.read_molecule_properties().values.tolist() == [
        ["gly | gly_ZH", "", "ensemble_cosmo_logp", "3.0"]
    ]
    # Per-conformer results land on their own conformer files.
    for idx, stem in enumerate(pooled):
        mol = cpd.extract_mol(cpd.results_dir / f"{stem}.sdf")
        assert mol.GetDoubleProp(DESCRIPTOR) == float(idx)
    conformer_df = pd.read_csv(cpd.conformer_csv).set_index("Conformation")
    assert conformer_df.loc[pooled, DESCRIPTOR].tolist() == [0.0, 1.0, 2.0]
    assert not cpd.extract_mol(cpd.results_dir / "gly_A_c0.sdf").HasProp(DESCRIPTOR)
    assert worker_path[0].dir == cpd.dir


def test_default_runs_each_state_separately(tmp_path, monkeypatch):
    results = tmp_path / "results"
    cpd = _make_glycine(results)
    calls = []
    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties,
        "run_cosmo_calculation",
        _fake_calculation(calls),
    )
    cosmotherm_properties.run_local(_config(results, [{"backend": "cosmo_logp"}]))
    assert sorted(files for _backend, files in calls) == [
        ["gly_A_c0"],
        ["gly_ZH_c0"],
        ["gly_c0", "gly_c1"],
    ]
    assert sorted(cpd.read_molecule_properties().values.tolist()) == [
        ["gly", "", "cosmo_logp", "2.0"],
        ["gly_A", "", "cosmo_logp", "1.0"],
        ["gly_ZH", "", "cosmo_logp", "1.0"],
    ]


@pytest.mark.parametrize(
    "missing_state, pooled",
    [("gly", ["gly_ZH_c0"]), ("gly_ZH", ["gly_c0", "gly_c1"])],
)
def test_group_skips_states_without_cosmo_files(tmp_path, monkeypatch, missing_state, pooled):
    results = tmp_path / "results"
    cpd = _make_glycine(results)
    for sdf_file in cpd.registry_handler.get_result_files(missing_state):
        sdf_file.with_suffix(".cosmo").unlink()
    calls = []
    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties,
        "run_cosmo_calculation",
        _fake_calculation(calls),
    )
    config = _config(results, [LOGP_TASK], states={"charges": [0]}, group_by="charge")
    (worker_path,) = cosmotherm_properties.get_worker_paths(config)
    assert worker_path[1].stem == pooled[0]
    cosmotherm_properties.run_local(config)
    assert calls == [("cosmo_logp", pooled)]
    log_text = worker_path[2].read_text()
    assert f"No COSMO files available for state {missing_state!r}; skipping." in log_text
    assert cpd.read_molecule_properties().values.tolist() == [
        ["gly | gly_ZH", "", "ensemble_cosmo_logp", str(float(len(pooled)))]
    ]


def test_group_skips_missing_cosmo_and_preserves_conformer_mapping(tmp_path, monkeypatch):
    results = tmp_path / "results"
    cpd = _make_glycine(results)
    (cpd.results_dir / "gly_c1.cosmo").unlink()
    calls = []
    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties,
        "run_cosmo_calculation",
        _fake_calculation(calls),
    )
    config = _config(
        results, [LOGP_TASK, DESCRIPTOR_TASK], states={"charges": [0]}, group_by="charge"
    )
    cosmotherm_properties.run_local(config)
    pooled = ["gly_c0", "gly_ZH_c0"]
    assert calls == [("cosmo_logp", pooled), ("cosmo_descriptors", pooled)]
    assert "Could not find COSMO file for" in (cpd.log_dir / "gly_c0.log").read_text()
    assert cpd.read_molecule_properties().values.tolist() == [
        ["gly | gly_ZH", "", "ensemble_cosmo_logp", "2.0"]
    ]
    conformer_df = pd.read_csv(cpd.conformer_csv).set_index("Conformation")
    assert conformer_df.loc[pooled, DESCRIPTOR].tolist() == [0.0, 1.0]
    assert not cpd.extract_mol(cpd.results_dir / "gly_c1.sdf").HasProp(DESCRIPTOR)

    # Per-state calculations still skip single conformers without a COSMO file.
    cosmotherm_properties.run_local(_config(results, [{"backend": "cosmo_logp"}]))
    assert ("cosmo_logp", ["gly_c0"]) in calls


def _run_task_array(config, control_file, task_ids):
    for task_id in task_ids:
        task_input = CalculationInput(
            results_directory=config.input.results_directory,
            task_control_file=control_file,
            task_id=task_id,
        )
        cosmotherm_properties.run_local(config.model_copy(update={"input": task_input}))


def test_grouped_rerun_with_missing_state_updates_same_result(tmp_path, monkeypatch):
    results = tmp_path / "results"
    cpd = _make_glycine(results)
    calls = []
    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties,
        "run_cosmo_calculation",
        _fake_calculation(calls),
    )
    config = _config(results, [LOGP_TASK], states={"charges": [0]}, group_by="charge")
    cosmotherm_properties.run_local(config)

    (cpd.results_dir / "gly_ZH_c0.cosmo").unlink()
    cosmotherm_properties.run_local(config)
    assert calls == [
        ("cosmo_logp", ["gly_c0", "gly_c1", "gly_ZH_c0"]),
        ("cosmo_logp", ["gly_c0", "gly_c1"]),
    ]
    assert cpd.read_molecule_properties().values.tolist() == [
        ["gly | gly_ZH", "", "ensemble_cosmo_logp", "2.0"]
    ]


def test_grouped_task_array_slices_calculate_each_group_once(tmp_path, monkeypatch):
    results = tmp_path / "results"
    _make_glycine(results, "gly")
    _make_glycine(results, "ala")
    calls = []
    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties,
        "run_cosmo_calculation",
        _fake_calculation(calls),
    )
    config = _config(results, [LOGP_TASK], group_by="charge")
    worker_paths = cosmotherm_properties.get_worker_paths(config)
    assert len(worker_paths) == 4  # two compounds x charges -1 and 0
    control_file = tmp_path / "control.json"
    num_tasks = submission_files.write_task_control(worker_paths, control_file, jobs_per_task=1)
    for task_id in range(1, num_tasks + 1):
        task_config = config.model_copy(
            update={
                "input": CalculationInput(
                    results_directory=results, task_control_file=control_file, task_id=task_id
                )
            }
        )
        cosmotherm_properties.run_local(task_config)
    assert sorted(files for _backend, files in calls) == [
        ["ala_A_c0"],
        ["ala_c0", "ala_c1", "ala_ZH_c0"],
        ["gly_A_c0"],
        ["gly_c0", "gly_c1", "gly_ZH_c0"],
    ]
    assert not list(tmp_path.rglob("*_status_*.json"))


def test_check_uses_group_scope_labels(tmp_path, caplog):
    results = tmp_path / "results"
    cpd = _make_glycine(results)
    cpd.add_properties_to_molecule_csv(
        ["gly", "gly_ZH"], {"ensemble_cosmo_logp": ScalarProperty(1.0)}
    )
    config = _config(results, [LOGP_TASK], states={"charges": [0]}, group_by="charge")
    worker_paths = cosmotherm_properties.get_worker_paths(config)
    tasks = config.cosmo_property_options.calculation_tasks
    with caplog.at_level(logging.INFO):
        check_results.check_cosmotherm_calculation(worker_paths, tasks, ["gly | gly_ZH"])
    assert "succeeded for 1/1" in caplog.text


@pytest.mark.parametrize("wait", [False, True])
def test_submit_checks_stored_group_results_only_when_waiting(tmp_path, monkeypatch, wait):
    results = tmp_path / "results"
    _make_glycine(results)
    config = _config(results, [LOGP_TASK], states={"charges": [0]}, group_by="charge")
    config.submission_config.wait = wait
    worker_paths = cosmotherm_properties.get_worker_paths(config)
    monkeypatch.setattr(cosmotherm_properties, "get_worker_paths", lambda _config: worker_paths)
    submit = MagicMock()
    check = MagicMock()
    monkeypatch.setattr(cosmotherm_properties.submission, "submit", submit)
    monkeypatch.setattr(cosmotherm_properties, "check_cosmotherm_calculation", check)

    cosmotherm_properties.submit(config)

    submit.assert_called_once_with(
        worker_paths=worker_paths, config=config, command=cosmotherm_properties.COMMAND
    )
    if wait:
        check.assert_called_once_with(
            worker_paths, config.cosmo_property_options.calculation_tasks, ["gly | gly_ZH"]
        )
    else:
        check.assert_not_called()


def _submit_with_local_task_array(monkeypatch, results):
    def fake_submit(worker_paths, config, command):
        control_file = results / "control.json"
        num_tasks = submission_files.write_task_control(worker_paths, control_file)
        _run_task_array(config, control_file, range(1, num_tasks + 1))

    monkeypatch.setattr(cosmotherm_properties.submission, "submit", fake_submit)


def test_submitted_group_skips_missing_registered_conformer(tmp_path, monkeypatch):
    results = tmp_path / "results"
    cpd = _make_glycine(results)
    for suffix in (".sdf", ".cosmo"):
        (cpd.results_dir / f"gly_c1{suffix}").unlink()
    calls = []
    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties,
        "run_cosmo_calculation",
        _fake_calculation(calls),
    )
    _submit_with_local_task_array(monkeypatch, results)
    config = _config(results, [LOGP_TASK], states={"charges": [0]}, group_by="charge")
    config.submission_config.submit = True
    config.submission_config.wait = True

    cosmotherm_properties.submit(config)
    assert calls == [("cosmo_logp", ["gly_c0", "gly_ZH_c0"])]
    assert cpd.read_molecule_properties().values.tolist() == [
        ["gly | gly_ZH", "", "ensemble_cosmo_logp", "2.0"]
    ]
    assert not list(results.rglob("*_status_*.json"))
    assert "gly_c1.sdf" in (cpd.log_dir / "gly_c0.log").read_text()


@pytest.mark.parametrize("group_by", ["state", "charge"])
def test_scopes_without_any_cosmo_file_are_skipped(tmp_path, monkeypatch, caplog, group_by):
    results = tmp_path / "results"
    gly = _make_glycine(results)
    for state in ("gly", "gly_ZH"):
        for sdf_file in gly.registry_handler.get_result_files(state):
            sdf_file.with_suffix(".cosmo").unlink()
    # A selected state without any registered result conformer.
    ala = create_cpd_dir(results / "ala", create_new=True)
    _add_state(ala, "ala", "CC(N)C(=O)O", 0)
    calls = []
    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties,
        "run_cosmo_calculation",
        _fake_calculation(calls),
    )
    config = _config(results, [LOGP_TASK], states={"charges": [0]}, group_by=group_by)
    assert cosmotherm_properties.get_worker_paths(config) == []
    with caplog.at_level(logging.WARNING):
        cosmotherm_properties.run_local(config)
    assert calls == []
    assert "No COSMO files found for ala" in caplog.text
    assert "No COSMO files found for gly" in caplog.text
    assert gly.read_molecule_properties().empty

    # Selecting no registered state is not a failure: there is nothing to schedule.
    no_match = _config(results, [LOGP_TASK], states={"charges": [2]}, group_by="charge")
    assert cosmotherm_properties.get_worker_paths(no_match) == []


@pytest.mark.parametrize("group_by", ["state", "charge"])
def test_logp_uses_available_cosmo_without_sdf(tmp_path, monkeypatch, group_by):
    results = tmp_path / "results"
    cpd = _make_glycine(results)
    (cpd.results_dir / "gly_c0.sdf").unlink()
    calls = []
    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties,
        "run_cosmo_calculation",
        _fake_calculation(calls),
    )
    config = _config(results, [LOGP_TASK], states={"charges": [0]}, group_by=group_by)
    cosmotherm_properties.run_local(config)
    expected = (
        [["gly_c0", "gly_c1", "gly_ZH_c0"]]
        if group_by == "charge"
        else [["gly_c0", "gly_c1"], ["gly_ZH_c0"]]
    )
    assert sorted(files for _backend, files in calls) == sorted(expected)
