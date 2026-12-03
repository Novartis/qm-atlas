"""COSMOtherm property calculation CLI.

Perform COSMOtherm calculations to compute properties like logP, free energy of solvation, conformer-dependent descriptors, or PSA.

``cosmo_property_options.states.charges`` selects the registered states by formal charge
(all states when omitted; charge 0 includes zwitterions). ``group_by: state`` (default)
calculates every selected state separately. ``group_by: charge`` pools the COSMO files of
all registered states sharing a formal charge into one solute ensemble per compound and
charge; its whole-molecule results are stored under the group label (e.g.
``mol | mol_ZH``, a single state's name for one-member groups) and per-conformer results
on the original conformer files. A group missing the SDF or COSMO file of any registered
result conformer is not calculated and reported as failed. Use a distinct ``property_prefix`` (e.g. ``ensemble_``) to keep
grouped results apart from per-state results of the same task.

The completion report counts a calculation task only if it succeeded in the current run;
task-array tasks record their outcomes next to the task control file for :func:`submit`.
"""

import logging
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from hpc_funcs.files import generate_name
from jsonargparse import ActionConfigFile, ArgumentParser  # type: ignore[attr-defined]
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from qm_atlas.command_line.base_config import (
    BaseInterfaceConfig,
    SubmissionConfig,
    apply_software_config,
    extract_cpd_dirs,
    extract_worker_paths,
    setup_logging,
)
from qm_atlas.command_line.file_interface import compound_dir, submission_files, task_files
from qm_atlas.command_line.file_interface.submission_files import WorkerPath
from qm_atlas.command_line.utils import submission
from qm_atlas.command_line.utils.check_results import check_cosmotherm_calculation
from qm_atlas.command_line.utils.output_names import (
    PRINT_OUTPUT_NAMES_FLAGS,
    extract_config_path,
    format_output_names,
    load_options_section,
)
from qm_atlas.tasks import cosmo_properties

_logger = logging.getLogger(__name__)

COMMAND = "qm-atlas cosmotherm_properties"


OPTIONS_REGISTRY = {
    "cosmo_logp": cosmo_properties.CosmoLogPConfig,
    "cosmo_delta_g": cosmo_properties.CosmoDeltaGConfig,
    "cosmo_descriptors": cosmo_properties.CosmoDescriptorsConfig,
    "cosmo_psa": cosmo_properties.CosmoPsaConfig,
    "cosmo_perm": cosmo_properties.CosmoPermConfig,
}


class CosmoStateSelection(BaseModel):
    """Registered states to calculate, selected by formal charge."""

    model_config = ConfigDict(extra="forbid")

    charges: list[int] | None = Field(
        default=None,
        description="Formal charges of the registered states to calculate (0 includes "
        "zwitterions); all registered states when omitted",
    )


class CosmoPropertyOptions(BaseModel):

    states: CosmoStateSelection = Field(
        default_factory=CosmoStateSelection,
        description="Registered states to calculate, selected by formal charge.",
    )
    group_by: Literal["state", "charge"] = Field(
        default="state",
        description="'state': calculate each selected state separately. 'charge': pool the "
        "COSMO files of all selected states with the same formal charge into one solute "
        "ensemble per compound and charge, stored under the group label (e.g. 'mol | mol_ZH').",
    )
    calculation_tasks: list[cosmo_properties.CosmoTaskConfig] = Field(
        default_factory=list, description="List of COSMO calculation tasks to perform."
    )

    @staticmethod
    def _deserialize_config(v: Any) -> Any:
        """Convert dict to appropriate COSMO options class based on backend field."""
        if isinstance(v, dict):
            config_name = v.get("backend", "undefined")
            if config_name not in OPTIONS_REGISTRY:
                raise ValueError(f"Unknown COSMO calculation name: {config_name}")
            options_cls = OPTIONS_REGISTRY[config_name]
            return options_cls(**v)
        return v

    @field_validator("calculation_tasks", mode="before")
    @classmethod
    def deserialize_configs(cls, v: Any) -> Any:
        """Deserialize COSMO config sequences from dicts."""
        if isinstance(v, list):
            return [cls._deserialize_config(item) for item in v]
        return v

    @model_validator(mode="after")
    def validate_calculation_tasks(self) -> "CosmoPropertyOptions":
        """Validate that there will be no clashes of property names between different calculation tasks."""
        tasks_to_calculation_prefices = defaultdict(set)
        for task in self.calculation_tasks:
            calculator_name = task.backend
            property_prefix = task.get_property_prefix()
            if property_prefix in tasks_to_calculation_prefices[calculator_name]:
                raise ValueError(
                    f"You have several instances of {calculator_name} calculations with the same property prefix {property_prefix}."
                    "This will lead to clashes in property names. Please make sure that each calculation task has a unique property prefix."
                )
            tasks_to_calculation_prefices[calculator_name].add(property_prefix)
        return self


# ---------------------------------------------------------------------------
# Different Defaults for Submitted Jobs
# ---------------------------------------------------------------------------


class CosmoPropertySubmissionConfig(SubmissionConfig):
    # Inherit all fields from SubmissionConfig, override certain default values for this workflow
    cores_per_task: int = Field(
        default=1,
        description="Number of cores to allocate per task",
        ge=1,
    )
    max_time: str = Field(
        default="4hours",
        description="Maximum wall-clock time per job (e.g., '10hours', '2days')",
    )
    name: str = Field(
        default="QMA_CosmoProp",
        description="Name for the job",
    )


# ---------------------------------------------------------------------------
# Top-level Configuration
# ---------------------------------------------------------------------------


class CosmoPropertyInterfaceConfig(BaseInterfaceConfig):
    """Complete configuration for COSMOtherm Property workflow."""

    command: Literal["cosmotherm_properties"] = Field(
        default="cosmotherm_properties",
        description="CLI command name",
    )
    submission_config: CosmoPropertySubmissionConfig = Field(  # type: ignore[assignment]
        default_factory=CosmoPropertySubmissionConfig,
        description="UGE job submission settings",
    )
    cosmo_property_options: CosmoPropertyOptions = Field(
        default_factory=CosmoPropertyOptions,
        description="COSMOtherm Property workflow specific options",
    )


# ---------------------------------------------------------------------------
# Configuration Loading
# ---------------------------------------------------------------------------


def load_config(argv: list[str] | None = None) -> CosmoPropertyInterfaceConfig:
    """Load and validate configuration using jsonargparse + Pydantic.

    Supports:
    - YAML config file via --config
    - Command-line argument overrides
    - Automatic type coercion

    Args:
        argv: Command-line arguments. If None, uses sys.argv[1:].

    Returns:
        CosmoPropertyInterfaceConfig: Validated configuration object.

    Raises:
        SystemExit: On parse errors or validation failures.
    """
    parser = ArgumentParser(
        description="COSMOtherm Property Workflow — Configure via YAML or CLI arguments.\n"
        "Run 'qm-atlas describe cosmo_tasks' to see available COSMO task types and their options.",
        env_prefix="qm_atlas_COSMO_PROPERTY_",
    )

    # Add --config to load from YAML file
    parser.add_argument(
        "--config",
        action=ActionConfigFile,
        help="Path to YAML config file",
    )

    # Add the full CosmoPropertyInterfaceConfig as structured arguments
    parser.add_class_arguments(CosmoPropertyInterfaceConfig)

    args = parser.parse_args(argv)
    interface_namespace = parser.instantiate_classes(args)
    config = CosmoPropertyInterfaceConfig(**interface_namespace)

    return config


# ---------------------------------------------------------------------------
# Core Workflow Functions
# ---------------------------------------------------------------------------


def run_local(config: CosmoPropertyInterfaceConfig) -> None:
    """Run COSMOtherm Property workflow locally.

    Args:
        config: CosmoPropertyInterfaceConfig with all settings.
    """

    logging_fmt = "%(asctime)s, %(name)s, %(levelname)s: %(message)s (%(filename)s:%(lineno)s)"
    logging_options = {
        "filemode": "a",
        "level": logging.DEBUG if config.verbose else logging.INFO,
        "format": logging_fmt,
        "datefmt": "%Y-%m-%d %H:%M:%S",
    }

    worker_paths = get_worker_paths(config)
    num_tasks = len(config.cosmo_property_options.calculation_tasks)
    # Outcomes of this run per worker path; a task of a task array records them for submit().
    attempt_status: dict[str, list[bool]] = {}
    status_file = None
    if config.input.task_control_file is not None and config.input.task_id is not None:
        status_file = submission_files.get_task_status_file(
            config.input.task_control_file, config.input.task_id
        )

    # The caller's logging is restored after the per-task log files to report the attempt.
    caller_handlers = list(logging.root.handlers)
    caller_level = logging.root.level
    prev_log_file = None
    try:
        for cpd_dir, sdf_file, log_file in worker_paths:

            # use new log file, if required
            if log_file != prev_log_file:
                task_files.change_log_file(log_file, **logging_options)
                prev_log_file = log_file

            start_time = time.perf_counter()
            task_succeeded = [False] * num_tasks

            try:
                task_succeeded = run_job(cpd_dir, sdf_file, config)

            except KeyboardInterrupt:
                _logger.error("Got ^C while running COSMOtherm property jobs.")
                sys.exit()

            except Exception as exc:  # pylint: disable=broad-except
                _logger.error(f"COSMOtherm Property workflow failed for {sdf_file}")
                _logger.error(f"Got Exception {exc}")
                _logger.error(traceback.format_exc())

            finally:
                attempt_status[worker_path_key(sdf_file)] = task_succeeded
                if status_file is not None:
                    submission_files.write_task_status(status_file, attempt_status)
                stop_time = time.perf_counter()
                eval_time = stop_time - start_time
                _logger.info(f"Evaluated COSMOtherm Property workflow in {eval_time:.2f} seconds")
    finally:
        task_files.reset_root_logging(caller_handlers, caller_level)

    if status_file is None:
        report_attempt(worker_paths, config.cosmo_property_options, attempt_status)


def worker_path_key(sdf_file: Path) -> str:
    """Return the key of a worker path in the outcomes recorded by :func:`run_local`."""
    return str(sdf_file.resolve())


def report_attempt(
    worker_paths: list[WorkerPath],
    options: CosmoPropertyOptions,
    attempt_status: dict[str, list[bool]],
) -> bool:
    """Log which calculation tasks of the worker paths succeeded in the current attempt.

    Args:
        worker_paths: The worker paths of the attempt.
        options: The options the attempt ran with.
        attempt_status: Outcomes per :func:`worker_path_key`, as recorded by :func:`run_local`.

    Returns:
        bool: True if every calculation task of every worker path succeeded.
    """
    scope_labels = [
        compound_dir.state_group_label(resolve_state_scope(cpd_dir, sdf_file, options))
        for cpd_dir, sdf_file, _log_file in worker_paths
    ]
    attempt_succeeded = [
        attempt_status.get(worker_path_key(sdf_file)) for _cpd_dir, sdf_file, _log in worker_paths
    ]
    return check_cosmotherm_calculation(
        worker_paths, options.calculation_tasks, scope_labels, attempt_succeeded
    )


def get_state_scopes(
    cpd_dir: compound_dir.CpdDir, options: CosmoPropertyOptions
) -> list[list[str]]:
    """Return the selected state scopes of a compound, each calculated as one ensemble.

    ``group_by: state`` yields one single-state scope per selected state in registry order;
    ``group_by: charge`` yields one scope per selected formal charge (ascending) with its
    member states in canonical order.
    """
    registry = cpd_dir.registry_handler.get_registry()
    charges = options.states.charges
    selected = [
        name for name, entry in registry.items() if charges is None or entry.charge in charges
    ]
    if options.group_by == "state":
        return [[name] for name in selected]
    by_charge: dict[int, list[str]] = defaultdict(list)
    for name in selected:
        by_charge[registry[name].charge].append(name)
    return [compound_dir.canonical_state_group(by_charge[charge]) for charge in sorted(by_charge)]


def get_cpd_worker_paths(
    cpd_dir: compound_dir.CpdDir, options: CosmoPropertyOptions
) -> list[WorkerPath]:
    """Return one worker path per selected state scope.

    The worker path points to a registered file of the scope; :func:`run_job`
    resolves the whole scope from it. ``group_by: state`` skips states without
    result files on disk. ``group_by: charge`` keeps every scope, anchored at its first
    registered result file (or the input file of its first state if none is registered)
    even if missing on disk, so that :func:`run_job` fails and reports an incomplete
    scope instead of omitting it.
    """
    worker_paths: list[WorkerPath] = []
    registry = cpd_dir.registry_handler
    for scope in get_state_scopes(cpd_dir, options):
        if options.group_by == "charge":
            sdf_files = [
                sdf_file for name in scope for sdf_file in registry.get_result_files(name)
            ]
            sdf_files = sdf_files or [registry.get_entry(scope[0]).input_file]
        else:
            sdf_files = [sdf_file for name in scope for sdf_file in cpd_dir.get_result_files(name)]
            if not sdf_files:
                label = compound_dir.state_group_label(scope)
                _logger.warning(f"No result sdf files found for {label} in {cpd_dir}")
                continue
        worker_paths.append((cpd_dir, sdf_files[0], cpd_dir.get_associated_log_file(sdf_files[0])))
    return worker_paths


def get_worker_paths(config: CosmoPropertyInterfaceConfig) -> list[WorkerPath]:
    """Return the worker paths of the selected state scopes.

    Task-control files already contain one worker path per scope, written by
    :func:`submit` before the work was split into task-array slices.
    """
    if config.input.task_control_file is not None:
        return extract_worker_paths(config.input, workflow_type="cosmotherm_properties")
    options = config.cosmo_property_options
    return [
        worker_path
        for cpd_dir in extract_cpd_dirs(config.input)
        for worker_path in get_cpd_worker_paths(cpd_dir, options)
    ]


def resolve_state_scope(
    cpd_dir: compound_dir.CpdDir, sdf_file: Path, options: CosmoPropertyOptions
) -> list[str]:
    """Return the selected state scope containing the state that owns *sdf_file*.

    Raises:
        ValueError: If the owning state is not selected by ``states.charges``.
    """
    state_name = cpd_dir.find_state_by_file(sdf_file)
    if options.group_by == "state" and options.states.charges is None:
        return [state_name]
    for scope in get_state_scopes(cpd_dir, options):
        if state_name in scope:
            return scope
    raise ValueError(
        f"State {state_name} of {sdf_file} is not selected by cosmo_property_options.states"
    )


def collect_scope_cosmo_files(
    cpd_dir: compound_dir.CpdDir, scope: list[str], require_complete: bool = False
) -> tuple[list[Path], list[Path]]:
    """Return the COSMO files of all result conformers of *scope* and their SDF files.

    Without *require_complete*, the result conformers on disk are used and those
    without a COSMO file are skipped with a warning. With *require_complete*, every
    result conformer registered for the scope (including optimized reference results)
    must have its SDF and COSMO file on disk.

    Raises:
        RuntimeError: If a state of the scope has no COSMO file at all, so the
            ensemble would silently miss that state, or, with *require_complete*,
            if the SDF or COSMO file of any registered result conformer is missing.
    """
    scope_label = compound_dir.state_group_label(scope)
    cosmo_files: list[Path] = []
    sdf_files: list[Path] = []
    for state_name in scope:
        if require_complete:
            state_sdf_files = cpd_dir.registry_handler.get_result_files(state_name)
        else:
            state_sdf_files = cpd_dir.get_result_files(state_name)
        num_state_files = 0
        for sdf_file in state_sdf_files:
            cosmo_file = cpd_dir.get_associated_cosmo_file(sdf_file)
            if require_complete:
                missing = [str(path) for path in (sdf_file, cosmo_file) if not path.is_file()]
                if missing:
                    raise RuntimeError(
                        f"Could not find registered file(s) {', '.join(missing)} of state "
                        f"{state_name}; skipping the COSMO calculations of {scope_label}, "
                        f"which need all its registered conformers"
                    )
            elif not cosmo_file.exists():
                _logger.warning(f"Could not find COSMO file for {sdf_file}, skipping")
                continue

            cosmo_files.append(cosmo_file)
            sdf_files.append(sdf_file)
            num_state_files += 1
        if num_state_files == 0:
            raise RuntimeError(
                f"No COSMO files found for state {state_name}; skipping the COSMO calculations "
                f"of {scope_label}"
            )
    return cosmo_files, sdf_files


def run_job(
    cpd_dir: compound_dir.CpdDir,
    sdf_file: Path,
    config: CosmoPropertyInterfaceConfig,
) -> list[bool]:
    """Run all calculation tasks on the state scope of *sdf_file* and store their results.

    Returns:
        list[bool]: Whether each configured calculation task stored its results in this run.

    Raises:
        RuntimeError: If the COSMO files of the scope are incomplete (see
            :func:`collect_scope_cosmo_files`); no task is run then.
    """
    cosmo_property_options = config.cosmo_property_options
    scope = resolve_state_scope(cpd_dir, sdf_file, cosmo_property_options)
    scope_label = compound_dir.state_group_label(scope)
    _logger.info(f"Working on {scope_label}")

    cosmo_files, cosmo_sdf_files = collect_scope_cosmo_files(
        cpd_dir, scope, require_complete=cosmo_property_options.group_by == "charge"
    )

    # Perform COSMO property calculations
    task_succeeded: list[bool] = []
    for task_options in cosmo_property_options.calculation_tasks:
        _logger.info(f"Running COSMO calculation task: {task_options.backend}")
        task_succeeded.append(False)

        try:
            calculated_results = cosmo_properties.run_cosmo_calculation(
                conformer_cosmo_files=cosmo_files,
                config=task_options,
            )
        except RuntimeError as exc:
            _logger.error(f"COSMO calculation task {task_options.backend} failed: {exc}")
            continue

        if calculated_results is None:
            _logger.error(f"COSMO calculation task {task_options.backend} returned no results.")
            continue

        if isinstance(calculated_results, dict):
            # Single result for the whole scope (e.g., logP, delta G)
            cpd_dir.add_properties_to_molecule_csv(
                scope if len(scope) > 1 else scope[0], calculated_results
            )

        elif isinstance(calculated_results, list):
            # Multiple results (e.g., descriptors for multiple conformers)
            if len(calculated_results) != len(cosmo_sdf_files):
                _logger.error(
                    f"COSMO calculation task {task_options.backend} returned "
                    f"{len(calculated_results)} results for {len(cosmo_sdf_files)} conformers "
                    f"of {scope_label}; results are not stored."
                )
                continue
            for conformer_sdf_file, result in zip(cosmo_sdf_files, calculated_results):
                cpd_dir.add_properties_to_sdf(conformer_sdf_file, result)
                cpd_dir.add_properties_to_conformer_csv(conformer_sdf_file, result)

        else:
            _logger.error(
                f"COSMO calculation task {task_options.backend} returned unsupported results "
                f"of type {type(calculated_results).__name__}; results are not stored."
            )
            continue

        task_succeeded[-1] = True
        _logger.info(f"Finished COSMO calculation task: {task_options.backend}")
    return task_succeeded


# ---------------------------------------------------------------------------
# Job Submission
# ---------------------------------------------------------------------------


def submit(config: CosmoPropertyInterfaceConfig) -> None:
    """Submit COSMOtherm Property jobs to cluster."""
    _logger.info("Preparing UGE job submission")
    _logger.info(f"Job name: {config.submission_config.name}")
    _logger.info(f"Cores per task: {config.submission_config.cores_per_task}")
    _logger.info(f"Max time: {config.submission_config.max_time}")

    # Extract worker paths (one per selected state scope) before splitting them into tasks
    worker_paths = get_worker_paths(config)

    if not worker_paths:
        raise ValueError("No molecules found to process")
    _logger.info(f"Found {len(worker_paths)} state scopes to process")

    if config.input.results_directory is None:
        raise ValueError(
            "results_directory must be specified in input configuration for submission"
        )
    task_uid = generate_name()
    control_file = submission_files.get_task_control_file(config.input.results_directory, task_uid)
    submission.submit(
        worker_paths=worker_paths,
        config=config,
        command=COMMAND,
        task_uid=task_uid,
    )

    if config.submission_config.wait:
        attempt_status = submission_files.read_task_status(control_file)
        report_attempt(worker_paths, config.cosmo_property_options, attempt_status)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def print_output_names(argv: list[str]) -> None:
    """Print the SDF property tags produced by the configured COSMO tasks.

    Reads the ``cosmo_property_options`` section from the ``--config`` file and
    lists the output property names without running any calculation.
    """
    config_path = extract_config_path(argv)
    if config_path is None:
        raise SystemExit("--print-output-names requires a --config <file> argument")
    section = load_options_section(config_path, "cosmo_property_options")
    options = CosmoPropertyOptions(**section)
    print(format_output_names(options.calculation_tasks))


def main(
    argv: list[str] | None = None,
    config: CosmoPropertyInterfaceConfig | None = None,
    log_file: Path | None = None,
) -> None:
    """Main entry point for the COSMOtherm Property CLI.

    Args:
        argv (list[str] | None):
            List of command-line arguments (for testing). If None, uses sys.argv[1:].
        config (CosmoPropertyInterfaceConfig | None):
            Optional CosmoPropertyInterfaceConfig object. If provided, overrides command-line arguments.
        log_file (Path | None):
            Optional file to append logs to.
    """
    if config is None:
        if argv is None:
            argv = sys.argv[1:]
        if any(flag in argv for flag in PRINT_OUTPUT_NAMES_FLAGS):
            print_output_names(argv)
            return
        config = load_config(argv=argv)
    apply_software_config(config.software_config)
    setup_logging(verbose=config.verbose, log_file=log_file)

    if config.submission_config.submit:
        submit(config)
    else:
        run_local(config)


if __name__ == "__main__":
    main()
