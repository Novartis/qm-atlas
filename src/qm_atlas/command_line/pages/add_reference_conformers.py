import logging
from pathlib import Path
from typing import Literal

from jsonargparse import ActionConfigFile, ArgumentParser  # type: ignore[attr-defined]
from pydantic import BaseModel, Field, field_validator
from rdkit import Chem

from qm_atlas.command_line.base_config import (
    apply_software_config,
    setup_logging,
    validate_results_dir,
)
from qm_atlas.command_line.file_interface import compound_dir, input_file

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Top-level Configuration
# ---------------------------------------------------------------------------


class ReferenceConformersInputConfig(BaseModel):

    command: Literal["add_reference_conformers"] = Field(
        default="add_reference_conformers",
        description="CLI command name",
    )
    input_file: list[Path] = Field(
        ...,
        description="Input files for the reference conformations (SDF) or directory paths",
    )
    results_directory: Path = Field(
        ...,
        description="Results directory where compound subdirectories will be created (will be created if missing)",
    )
    software_config: Path | None = Field(
        default=None,
        description="Path to software configuration YAML file (overrides qm_atlas_SOFTWARE_CONFIG_FILE env var)",
    )
    verbose: bool = Field(
        default=False,
        description="Enable verbose logging",
    )

    @field_validator("input_file", mode="after")
    @classmethod
    def validate_input_file(cls, v: list[Path]) -> list[Path]:
        """Resolve paths and validate existence and file type."""
        paths = [p.expanduser().resolve() for p in v]

        for path in paths:
            if not path.exists():
                raise ValueError(f"Input path does not exist: {path}")
            if path.is_file() and path.suffix.lower() != ".sdf":
                raise ValueError(f"Unsupported input file type: {path} (must be .sdf)")

        return paths

    @field_validator("results_directory", mode="after")
    @classmethod
    def validate_results_directory_field(cls, v: Path) -> Path:
        """Validate results directory using arg_utils validation."""
        validate_results_dir(v, create_if_missing=False)
        return v


# ---------------------------------------------------------------------------
# Configuration Loading
# ---------------------------------------------------------------------------


def load_config(argv: list[str] | None = None) -> ReferenceConformersInputConfig:
    """Load and validate configuration using jsonargparse + Pydantic.

    Supports:
    - YAML config file via --config
    - Command-line argument overrides
    - Automatic type coercion

    Args:
        argv: Command-line arguments. If None, uses sys.argv[1:].

    Returns:
        ReferenceConformersInputConfig: Validated configuration object.

    Raises:
        SystemExit: On parse errors or validation failures.
    """
    parser = ArgumentParser(
        description="ReSCoSS Conformer Generation — Configure via YAML or CLI arguments",
        env_prefix="qm_atlas_RESCOSS_",
    )

    # Add --config to load from YAML file
    parser.add_argument(
        "--config",
        action=ActionConfigFile,
        help="Path to YAML config file",
    )

    # Add the full ReferenceConformersInputConfig as structured arguments
    parser.add_class_arguments(ReferenceConformersInputConfig)

    args = parser.parse_args(argv)
    interface_namespace = parser.instantiate_classes(args)
    config = ReferenceConformersInputConfig(**interface_namespace)

    return config


# ---------------------------------------------------------------------------
# Connecting to the File Interface
# ---------------------------------------------------------------------------


def _find_cpd_dirs(results_dir: Path) -> list[compound_dir.CpdDir]:
    """Return all compound directories directly under *results_dir*."""
    cpd_dirs: list[compound_dir.CpdDir] = []
    for sub_dir in results_dir.iterdir():
        if sub_dir.is_dir() and compound_dir.is_cpd_dir(sub_dir):
            cpd_dirs.append(compound_dir.create_cpd_dir(sub_dir, create_new=False))
    return cpd_dirs


def _find_owning_states(
    cpd_dirs: list[compound_dir.CpdDir], mol: Chem.Mol
) -> list[tuple[compound_dir.CpdDir, str]]:
    """Return all registered exact matches, falling back to stereo-insensitive matches."""
    registries = [(cpd_dir, cpd_dir.registry_handler.get_registry()) for cpd_dir in cpd_dirs]
    exact_smiles = compound_dir.canonical_smiles(mol)
    exact = [
        (cpd_dir, name)
        for cpd_dir, registry in registries
        for name, entry in registry.items()
        if entry.smiles == exact_smiles
    ]
    if exact:
        return exact
    flat_smiles = compound_dir.stereo_insensitive_smiles(mol)
    fallback = [
        (cpd_dir, name)
        for cpd_dir, registry in registries
        for name, entry in registry.items()
        if compound_dir.stereo_insensitive_from_smiles(entry.smiles) == flat_smiles
    ]
    if fallback:
        _logger.warning(
            f"No exact SMILES match for '{exact_smiles}'; using stereo-insensitive "
            f"matches {[f'{cpd_dir.cpd_name}/{name}' for cpd_dir, name in fallback]}."
        )
    return fallback


def register_reference_conformers(
    results_dir: Path,
    reference_conformers: list[Chem.Mol],
    occurrences: list[input_file.InputOccurrence] | None = None,
) -> list[input_file.InputOccurrence]:
    """Register every occurrence as a new reference, disambiguating chemical matches by name."""
    if occurrences is None:
        occurrences = []
        for mol in reference_conformers:
            name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
            normalized_name = input_file.make_name_compatible(name)
            occurrences.extend(
                input_file.InputOccurrence(
                    None, None, name, normalized_name, mol=mol, conf_id=conf_id
                )
                for conf_id in compound_dir.get_conf_ids(mol)
            )

    cpd_dirs = _find_cpd_dirs(results_dir)
    candidates_by_mol: dict[int, list[tuple[compound_dir.CpdDir, str]]] = {}
    for occurrence in occurrences:
        if occurrence.status or occurrence.mol is None:
            continue
        key, name = id(occurrence.mol), occurrence.normalized_name
        if key not in candidates_by_mol:
            candidates_by_mol[key] = _find_owning_states(cpd_dirs, occurrence.mol)
        candidates = candidates_by_mol[key]
        named = [c for c in candidates if name in (c[0].cpd_name, c[1])]
        if len(candidates) > 1 and len(named) == 1:
            candidates = named
        if len(candidates) != 1:
            matches = [f"{cpd_dir.cpd_name}/{state}" for cpd_dir, state in candidates]
            error = (
                f"Reference conformer '{name}' matches {matches or 'no registered state'}; "
                f"it must match exactly one state (use its exact compound or state name)."
            )
            _logger.error(
                f"{error} Source: {occurrence.source_file}, record {occurrence.source_record}."
            )
            occurrence.mark(input_file.STATUS_UNMAPPED, error)
            continue

        cpd_dir, state_name = candidates[0]
        if occurrence.record_mol is not None:
            ref_mol, conf_id = occurrence.record_mol, occurrence.record_mol.GetConformer().GetId()
        else:
            ref_mol, conf_id = occurrence.mol, occurrence.conf_id
        try:
            ref_file = cpd_dir.add_reference_input(
                ref_mol,
                conf_id=conf_id,
                state_name=state_name,
                input_name=occurrence.original_name or name,
            )
        except (OSError, ValueError) as e:
            error = f"Failed to register reference '{name}' for state '{state_name}': {e}"
            _logger.error(error)
            occurrence.mark(input_file.STATUS_FAILED, error)
            continue
        occurrence.compound_directory = cpd_dir.cpd_name
        occurrence.state_name = state_name
        occurrence.reference_id = ref_file.stem
        occurrence.mark(input_file.STATUS_REGISTERED)
        _logger.info(f"Registered reference conformer {name} in file {ref_file}")
    return occurrences


def main(
    argv: list[str] | None = None,
    config: ReferenceConformersInputConfig | None = None,
    log_file: Path | None = None,
) -> None:
    """Main entry point for the Reference Conformer Registration CLI.

    Args:
        argv (list[str] | None):
            List of command-line arguments (for testing). If None, uses sys.argv[1:].
        config (ReferenceConformersInputConfig | None):
            Optional ReferenceConformersInputConfig object. If provided, overrides command-line arguments.
        log_file (Path | None):
            Optional file to append logs to.
    """
    if config is None:
        config = load_config(argv=argv)
    apply_software_config(config.software_config)
    setup_logging(verbose=config.verbose, log_file=log_file)

    input_config = input_file.InputConfig(
        override_input_checks=True,
        require_hydrogens=True,
        require_3d=True,
    )

    occurrences: list[input_file.InputOccurrence] = []
    reference_conformers = input_file.read_all_molecules(
        config.input_file, input_config, occurrences=occurrences, per_occurrence=True
    )
    register_reference_conformers(
        config.results_directory,
        reference_conformers=reference_conformers,
        occurrences=occurrences,
    )
    input_file.append_input_table(
        config.results_directory, input_file.INPUT_KIND_REFERENCE, occurrences
    )


if __name__ == "__main__":
    main()
