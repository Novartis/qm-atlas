"""Tests for the cosmotherm_properties CLI page (config round-trip and offline runs)."""

import json
import logging

import pandas as pd
import pytest
from pydantic import ValidationError
from rdkit import Chem
from rdkit.Chem import AllChem

from qm_atlas.command_line.base_config import CalculationInput
from qm_atlas.command_line.file_interface import compound_dir, submission_files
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


def test_group_with_missing_state_inputs_is_not_calculated(tmp_path, monkeypatch):
    results = tmp_path / "results"
    cpd = _make_glycine(results)
    (cpd.results_dir / "gly_ZH_c0.cosmo").unlink()
    calls = []
    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties,
        "run_cosmo_calculation",
        _fake_calculation(calls),
    )
    config = _config(results, [LOGP_TASK], states={"charges": [0]}, group_by="charge")
    cosmotherm_properties.run_local(config)
    assert calls == []
    log_text = (cpd.log_dir / "gly_c0.log").read_text()
    assert "Could not find registered file(s)" in log_text
    assert cpd.read_molecule_properties().empty


def test_group_with_partial_conformer_set_is_not_calculated(tmp_path, monkeypatch):
    results = tmp_path / "results"
    cpd = _make_glycine(results)
    (cpd.results_dir / "gly_c1.cosmo").unlink()
    calls = []
    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties,
        "run_cosmo_calculation",
        _fake_calculation(calls),
    )
    config = _config(results, [LOGP_TASK], states={"charges": [0]}, group_by="charge")
    cosmotherm_properties.run_local(config)
    assert calls == []
    assert "gly_c1.cosmo of state gly; skipping the COSMO calculations of gly | gly_ZH" in (
        (cpd.log_dir / "gly_c0.log").read_text()
    )
    assert cpd.read_molecule_properties().empty

    # Per-state calculations still skip single conformers without a COSMO file.
    cosmotherm_properties.run_local(_config(results, [{"backend": "cosmo_logp"}]))
    assert ("cosmo_logp", ["gly_c0"]) in calls


def _run_task_array(config, worker_paths, control_file, task_ids):
    for task_id in task_ids:
        task_input = CalculationInput(
            results_directory=config.input.results_directory,
            task_control_file=control_file,
            task_id=task_id,
        )
        cosmotherm_properties.run_local(config.model_copy(update={"input": task_input}))


def test_failed_grouped_rerun_is_reported_despite_stored_result(tmp_path, monkeypatch, caplog):
    results = tmp_path / "results"
    cpd = _make_glycine(results)
    calls = []
    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties,
        "run_cosmo_calculation",
        _fake_calculation(calls),
    )
    config = _config(results, [LOGP_TASK], states={"charges": [0]}, group_by="charge")
    config.submission_config.submit = True
    config.submission_config.wait = True
    _submit_with_local_task_array(monkeypatch, results)
    with caplog.at_level(logging.INFO):
        cosmotherm_properties.submit(config)
    assert "succeeded for 1/1 tasks" in caplog.text

    (cpd.results_dir / "gly_ZH_c0.cosmo").unlink()
    caplog.clear()
    with caplog.at_level(logging.INFO):
        cosmotherm_properties.submit(config)
    assert "succeeded for 0/1 tasks" in caplog.text
    assert any(
        record.levelno == logging.ERROR
        and "gly | gly_ZH: cosmo_logp failed in the current attempt" in record.message
        for record in caplog.records
    )
    # The value of the earlier run is kept, not deleted.
    assert cpd.read_molecule_properties().values.tolist() == [
        ["gly | gly_ZH", "", "ensemble_cosmo_logp", "3.0"]
    ]


def test_report_requires_current_success_of_each_task(tmp_path, monkeypatch, caplog):
    results = tmp_path / "results"
    gly = _make_glycine(results, "gly")
    ala = _make_glycine(results, "ala")
    ala.add_properties_to_molecule_csv(
        ["ala", "ala_ZH"], {"ensemble_cosmo_logp": ScalarProperty(1.0)}
    )
    calls = []
    fake = _fake_calculation(calls)

    def run_cosmo_calculation(conformer_cosmo_files, config):
        if config.backend == "cosmo_logp" and conformer_cosmo_files[0].stem.startswith("ala"):
            raise RuntimeError("COSMOtherm failed")
        return fake(conformer_cosmo_files, config)

    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties, "run_cosmo_calculation", run_cosmo_calculation
    )
    config = _config(
        results, [LOGP_TASK, DESCRIPTOR_TASK], states={"charges": [0]}, group_by="charge"
    )
    options = config.cosmo_property_options
    worker_paths = cosmotherm_properties.get_worker_paths(config)
    assert [cpd_dir.dir for cpd_dir, _sdf, _log in worker_paths] == [ala.dir, gly.dir]
    control_file = submission_files.get_task_control_file(results, "attempt")
    submission_files.write_task_control(worker_paths, control_file)

    _run_task_array(config, worker_paths, control_file, [2])
    status = submission_files.read_task_status(control_file)
    with caplog.at_level(logging.INFO):
        assert not cosmotherm_properties.report_attempt(worker_paths, options, status)
    assert "succeeded for 2/4 tasks" in caplog.text
    assert "ala | ala_ZH: no outcome recorded for the current attempt" in caplog.text

    _run_task_array(config, worker_paths, control_file, [1])
    status = submission_files.read_task_status(control_file)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert not cosmotherm_properties.report_attempt(worker_paths, options, status)
    assert "succeeded for 3/4 tasks" in caplog.text
    assert "ala | ala_ZH: cosmo_logp failed in the current attempt" in caplog.text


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
        assert check_results.check_cosmotherm_calculation(
            worker_paths, tasks, ["gly | gly_ZH"], [[True]]
        )
    assert "succeeded for 1/1" in caplog.text


def _submit_with_local_task_array(monkeypatch, results):
    def fake_submit(worker_paths, config, command, task_uid):
        control_file = submission_files.get_task_control_file(results, task_uid)
        num_tasks = submission_files.write_task_control(worker_paths, control_file)
        _run_task_array(config, worker_paths, control_file, range(1, num_tasks + 1))

    monkeypatch.setattr(cosmotherm_properties.submission, "submit", fake_submit)


def test_group_with_missing_registered_conformer_fails(tmp_path, monkeypatch, caplog):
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
    store = []
    monkeypatch.setattr(
        compound_dir.CpdDir, "add_properties_to_molecule_csv", lambda *args: store.append(args)
    )
    _submit_with_local_task_array(monkeypatch, results)
    config = _config(results, [LOGP_TASK], states={"charges": [0]}, group_by="charge")
    config.submission_config.submit = True
    config.submission_config.wait = True

    with caplog.at_level(logging.INFO):
        cosmotherm_properties.submit(config)
    assert calls == []
    assert store == []
    assert "succeeded for 0/1 tasks" in caplog.text
    assert "gly | gly_ZH: cosmo_logp failed in the current attempt" in caplog.text
    (status_file,) = (results / submission_files.SCRATCH_DIR_NAME).glob("*_status_*.json")
    assert list(json.loads(status_file.read_text()).values()) == [[False]]
    assert "gly_c1.sdf" in (cpd.log_dir / "gly_c0.log").read_text()


def test_group_without_any_selected_result_file_is_kept_as_failed(tmp_path, monkeypatch, caplog):
    results = tmp_path / "results"
    gly = _make_glycine(results)
    for path in gly.results_dir.glob("gly_c*.*"):
        path.unlink()
    (gly.results_dir / "gly_ZH_c0.sdf").unlink()
    # A selected state without any registered result conformer.
    ala = create_cpd_dir(results / "ala", create_new=True)
    _add_state(ala, "ala", "CC(N)C(=O)O", 0)
    calls = []
    monkeypatch.setattr(
        cosmotherm_properties.cosmo_properties,
        "run_cosmo_calculation",
        _fake_calculation(calls),
    )
    config = _config(results, [LOGP_TASK], states={"charges": [0]}, group_by="charge")
    worker_paths = cosmotherm_properties.get_worker_paths(config)
    assert [(cpd_dir.dir, sdf_file) for cpd_dir, sdf_file, _log in worker_paths] == [
        (ala.dir, ala.input_dir / "ala.sdf"),
        (gly.dir, gly.results_dir / "gly_c0.sdf"),
    ]

    with caplog.at_level(logging.INFO):
        cosmotherm_properties.run_local(config)
    assert calls == []
    assert "succeeded for 0/2 tasks" in caplog.text
    assert "ala: cosmo_logp failed in the current attempt" in caplog.text
    assert "gly | gly_ZH: cosmo_logp failed in the current attempt" in caplog.text

    # Selecting no registered state is not a failure: there is nothing to schedule.
    no_match = _config(results, [LOGP_TASK], states={"charges": [2]}, group_by="charge")
    assert cosmotherm_properties.get_worker_paths(no_match) == []
