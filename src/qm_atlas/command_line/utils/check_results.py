import logging

from qm_atlas.command_line.base_config import worker_path_completed
from qm_atlas.command_line.file_interface import compound_dir
from qm_atlas.command_line.file_interface.submission_files import WorkerPath
from qm_atlas.tasks import common as calculated_properties
from qm_atlas.tasks.calculate_properties import CalculationConfig
from qm_atlas.tasks.cosmo_properties import CosmoDescriptorsConfig, CosmoPsaConfig

_logger = logging.getLogger(__name__)


def check_conformer_expansion(
    worker_paths: list[WorkerPath],
) -> None:
    """Logs Information about the success rate of the conformer expansion

    Args:
        worker_paths (list[WorkerPath]):
            the list of paths that the task array had to work on.
    """
    log_lines = list()
    num_total = len(worker_paths)
    num_succeeded = 0

    for cpd_dir, sdf_file, log_file in worker_paths:
        if not worker_path_completed(cpd_dir, sdf_file, "conformer_expansion"):
            mol_name = cpd_dir.find_state_by_file(sdf_file)
            log_lines.append(f": {cpd_dir.cpd_name}: {mol_name}: Check log file {log_file}")
            continue
        num_succeeded += 1

    _logger.info(f"Conformer expansion succeeded for {num_succeeded}/{num_total} molecules")
    if log_lines:
        _logger.info("Errors were encountered for the following compounds:")
        for line in log_lines:
            _logger.info(line)


def check_reference_optimization(worker_paths: list[WorkerPath]):
    """Logs Information about the success rate of the reference conformer optimization

    Args:
        worker_paths (list[WorkerPath]):
            the list of paths that the task array had to work on.
    """
    log_lines = list()
    num_total = len(worker_paths)
    num_succeeded = 0

    for cpd_dir, sdf_file, log_file in worker_paths:
        if not worker_path_completed(cpd_dir, sdf_file, "reference_optimization"):
            mol_name = cpd_dir.find_state_by_file(sdf_file)
            log_lines.append(f": {cpd_dir.cpd_name}: {mol_name}: Check log file {log_file}")
            continue
        num_succeeded += 1

    _logger.info(
        f"Optimized reference conformations were found for {num_succeeded}/{num_total} conformers"
    )
    if log_lines:
        _logger.info("Errors were encountered for the following compounds:")
        for line in log_lines:
            _logger.info(line)


def check_conformer_property_calculation(
    worker_paths: list[WorkerPath],
    conformer_properties: list[CalculationConfig],
):

    log_lines = list()
    num_total = len(worker_paths) * len(conformer_properties)
    num_succeeded = 0

    for cpd_dir, sdf_file, log_file in worker_paths:
        mol = cpd_dir.extract_mol(sdf_file)
        for prop_config in conformer_properties:
            expected_properties = prop_config.get_property_names()
            property_types = prop_config.get_property_types()
            for prop in expected_properties.values():

                prop_type = property_types.get(prop, None)

                if prop_type == calculated_properties.AtomBasedProperty:
                    # check for atom-based property
                    prop_found = False
                    for atom in mol.GetAtoms():
                        if atom.HasProp(prop):
                            prop_found = True
                            break
                    if not prop_found:
                        log_lines.append(
                            f": {sdf_file.stem}: {prop_config.backend} misseys {prop}: Check log file {log_file}"
                        )
                        break

                elif not mol.HasProp(prop):
                    log_lines.append(
                        f": {sdf_file.stem}: {prop_config.backend} misses {prop}: Check log file {log_file}"
                    )
                    break
            else:
                num_succeeded += 1

    _logger.info(f"Property calculation succeeded for {num_succeeded}/{num_total} tasks")
    if log_lines:
        _logger.info("Errors were encountered for the following tasks:")
        for line in log_lines:
            _logger.info(line)


def check_cosmotherm_calculation(
    worker_paths: list[WorkerPath],
    cosmotherm_properties: list[CalculationConfig],
    scope_labels: list[str],
    attempt_succeeded: list[list[bool] | None],
) -> bool:
    """Logs information about the success rate of the COSMOtherm property calculation

    A task only counts as succeeded if the current attempt reported success for it and its
    results are stored; results of earlier attempts alone do not count.

    Args:
        worker_paths (list[WorkerPath]):
            the list of paths that the task array had to work on.
        cosmotherm_properties (list[CalculationConfig]):
            the requested COSMO calculation tasks.
        scope_labels (list[str]):
            ``State_Name`` storing the whole-molecule results of each worker path (e.g. a
            state group label).
        attempt_succeeded (list[list[bool] | None]):
            per worker path, whether the current attempt succeeded for each requested task,
            or None if the attempt recorded no outcome (e.g. the task was killed).

    Returns:
        bool: True if all tasks of all worker paths succeeded.
    """
    log_lines = list()
    num_total = len(worker_paths) * len(cosmotherm_properties)
    num_succeeded = 0

    for idx, (cpd_dir, sdf_file, log_file) in enumerate(worker_paths):
        cpd_name = scope_labels[idx]
        task_succeeded = attempt_succeeded[idx]
        if task_succeeded is None or len(task_succeeded) != len(cosmotherm_properties):
            log_lines.append(
                f": {cpd_name}: no outcome recorded for the current attempt: Check log file {log_file}"
            )
            continue
        for prop_config, succeeded in zip(cosmotherm_properties, task_succeeded):

            if not succeeded:
                log_lines.append(
                    f": {cpd_name}: {prop_config.backend} failed in the current attempt: Check log file {log_file}"
                )

            elif isinstance(prop_config, (CosmoDescriptorsConfig, CosmoPsaConfig)):
                # Failed attempts may lack the worker-path file, so read it only here.
                mol = cpd_dir.extract_mol(sdf_file)
                expected_properties = prop_config.get_property_names()
                for prop in expected_properties.values():
                    if not mol.HasProp(prop):
                        log_lines.append(
                            f": {sdf_file.stem}: {prop_config.backend} misses {prop}: Check log file {log_file}"
                        )
                        break
                else:
                    num_succeeded += 1

            else:
                # check whole-molecule csv
                whole_mol_csv = cpd_dir.molecule_csv
                property_df = cpd_dir.read_molecule_properties()

                for prop in prop_config.get_property_names().values():

                    value = compound_dir.find_property_value(property_df, cpd_name, prop)
                    if value is None:
                        log_lines.append(
                            f": {sdf_file.stem}: {prop_config.backend} misses {prop} for {cpd_name} in {whole_mol_csv}: Check log file {log_file}"
                        )
                        break
                    if compound_dir.is_nan_property_value(value):
                        log_lines.append(
                            f": {sdf_file.stem}: {prop_config.backend} has invalid value for {prop} for {cpd_name} in {whole_mol_csv}: Check log file {log_file}"
                        )
                        break
                else:
                    num_succeeded += 1

    _logger.info(
        f"Cosmotherm property calculation succeeded for {num_succeeded}/{num_total} tasks"
    )
    if log_lines:
        _logger.error("Errors were encountered for the following tasks:")
        for line in log_lines:
            _logger.error(line)
    return num_succeeded == num_total
