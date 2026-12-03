"""Write compound-local long and wide summaries of stored properties and pKas.

``<compound>_summary.csv`` lists the selected state, state-group, and reference
properties with the columns ``State_Name,Reference_ID,Property_Name,Property_Value``.
``<compound>_summary_wide.csv`` has one row of scalar cells. Its column names contain
neither compound nor state names, so wide summaries of a batch share their columns:

* ``state_<role>_<property>`` for state-wide values. The role is the chemical charge
  class of the state: ``N`` neutral without ionic centers (bond-local charge separation
  as in nitro groups included), ``ZH`` zwitterion with separate cationic and anionic
  centers, ``A``/``AA`` charge -1/-2, ``BH``/``BHH`` charge +1/+2. Further states of the same role are numbered
  ``A2``, ``A3``, ... in sorted state-name order (records, not chemical equivalence);
  ``state_<role>.states`` names the registered state.
* ``state_<role>_reference_<k>_<property>`` for the k-th registered reference of the
  state, with ``state_<role>_reference_<k>.ids`` naming the reference.
* ``<property>`` for charge-group values of charge 0 (e.g. ``cosmotherm_properties``
  with ``group_by: charge``) and ``charge_<+q|-q>_<property>`` for other charges, with
  ``<column>.states`` naming the group members (``mol | mol_ZH``). A one-state group is
  stored under the state name; list its properties in ``charge_groups.properties`` to
  report them as group columns for every compound.
* finite pKas ranked per method (acidic ascending, basic descending).

Array and mapping values (e.g. tensor or atom-based aggregates) are split into one
column per component, suffixed with the 0-based index or key of each nesting level.
State-group rows with a malformed label or a ``Reference_ID`` fail the compound before
any summary is written.

Both files are rebuilt from the source tables on every run; nothing is recalculated.
Filters combine with logical AND; pKa selection does not depend on the state filter.
"""

import json
import logging
import math
from pathlib import Path
from typing import Literal

import pandas as pd
from jsonargparse import ActionConfigFile, ArgumentParser  # type: ignore[attr-defined]
from pydantic import BaseModel, ConfigDict, Field, field_validator
from rdkit import Chem

from qm_atlas import utils
from qm_atlas.command_line.base_config import (
    CalculationInput,
    apply_software_config,
    extract_cpd_dirs,
    setup_logging,
)
from qm_atlas.command_line.file_interface import compound_dir, task_files
from qm_atlas.wrappers.moka.process import get_charge_suffix

_logger = logging.getLogger(__name__)
COMMAND = "qm-atlas summarize"
SummaryRecord = tuple[str, str, str, str]
# Formal charge of a charge-group record, None for state and reference records.
ScopedRecord = tuple[int | None, SummaryRecord]
NEUTRAL_ROLE = "N"
ZWITTERION_ROLE = "ZH"


class _Options(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StateSelection(_Options):
    """State filter; state names cannot be selected."""

    charges: list[int] | None = Field(
        default=None,
        description="Formal charges of the states to include (0 includes zwitterions); "
        "all states when omitted",
    )


class PropertySelection(_Options):
    names: list[str] | None = Field(
        default=None,
        description="Property names to include, NaN where not stored; "
        "all stored properties when omitted",
    )

    @field_validator("names")
    @classmethod
    def validate_names(cls, v: list[str] | None) -> list[str] | None:
        for name in v or []:
            compound_dir.validate_property_name(name)
        return v


class ReferenceSelection(_Options):
    include: bool = Field(default=True, description="Include reference-specific properties")
    ids: list[str] | None = Field(
        default=None,
        description="Reference IDs to include (unregistered IDs are skipped with a warning); "
        "all references when omitted",
    )


class ChargeGroupSelection(_Options):
    properties: list[str] = Field(
        default_factory=list,
        description="Properties calculated per charge group (cosmotherm_properties with "
        "group_by: charge). They are reported in charge-group columns, also for one-state "
        "groups stored under the state name, and never as state columns",
    )

    @field_validator("properties")
    @classmethod
    def validate_properties(cls, v: list[str]) -> list[str]:
        for name in v:
            compound_dir.validate_property_name(name)
        return v


class PkaSelection(_Options):
    include: bool = Field(default=True, description="Rank pKas into the wide summary")
    methods: list[str] | None = Field(
        default=None, description="pKa methods to include; all methods when omitted"
    )


class SummaryOptions(_Options):
    states: StateSelection = Field(default_factory=StateSelection)
    properties: PropertySelection = Field(default_factory=PropertySelection)
    references: ReferenceSelection = Field(default_factory=ReferenceSelection)
    charge_groups: ChargeGroupSelection = Field(default_factory=ChargeGroupSelection)
    pka: PkaSelection = Field(default_factory=PkaSelection)


class SummarizeInterfaceConfig(BaseModel):
    """Complete configuration for the summarize workflow."""

    command: Literal["summarize"] = Field(default="summarize", description="CLI command name")
    input: CalculationInput = Field(
        description="Results directory containing compound subdirectories to summarize",
    )
    summary_options: SummaryOptions = Field(
        default_factory=SummaryOptions, description="Summary selection (filters combine with AND)"
    )
    software_config: Path | None = Field(
        default=None,
        description="Path to software configuration YAML file (overrides qm_atlas_SOFTWARE_CONFIG_FILE env var)",
    )
    verbose: bool = Field(default=False, description="Enable verbose logging")


def load_config(argv: list[str] | None = None) -> SummarizeInterfaceConfig:
    """Load and validate configuration using jsonargparse + Pydantic."""
    parser = ArgumentParser(
        description="Summarize Workflow — Write <compound>_summary.csv and "
        "<compound>_summary_wide.csv in each compound directory.",
        env_prefix="qm_atlas_SUMMARIZE_",
    )
    parser.add_argument("--config", action=ActionConfigFile, help="Path to YAML config file")
    parser.add_class_arguments(SummarizeInterfaceConfig)
    args = parser.parse_args(argv)
    return SummarizeInterfaceConfig(**parser.instantiate_classes(args))


def build_summary_records(
    cpd_dir: compound_dir.CpdDir, options: SummaryOptions
) -> list[ScopedRecord]:
    """Select the ``(state, reference_id, property, value)`` records of both summaries.

    Requested names are reported for every selected state and reference (``NaN`` if not
    stored). Otherwise the stored names of each state and of its selected references are
    used, reporting a reference lacking a sibling's value as ``NaN`` to keep alignment.
    Charge-group records follow: the values stored under the label of all registered
    states of a selected charge. Group labels of a former registry are skipped.

    Raises:
        ValueError: If a stored state group row is malformed: its label is not canonical
            or it has a Reference_ID.
    """
    stored = {
        (state, ref, name): value
        for state, ref, name, value in cpd_dir.read_molecule_properties().itertuples(
            index=False, name=None
        )
    }
    for state, reference_id, name in stored:
        if compound_dir.PKA_STATES_SEPARATOR not in state:
            continue
        try:
            compound_dir.parse_state_group_label(state)
        except ValueError as exc:
            raise ValueError(f"{cpd_dir.molecule_csv}: {exc}") from exc
        if reference_id:
            raise ValueError(
                f"{cpd_dir.molecule_csv}: property '{name}' of state group '{state}' has "
                f"Reference_ID '{reference_id}'; state group rows must not reference a "
                f"conformer"
            )

    registry = cpd_dir.registry_handler.get_registry()
    refs = options.references
    if refs.include and refs.ids is not None:
        known = {ref.input_file.stem for entry in registry.values() for ref in entry.references}
        for reference_id in dict.fromkeys(refs.ids):
            if reference_id not in known:
                _logger.warning(
                    f"Reference '{reference_id}' is not registered in {cpd_dir.cpd_name}; skipping it"
                )

    charges = options.states.charges
    requested = options.properties.names
    group_names = set(options.charge_groups.properties)
    records: list[ScopedRecord] = []
    for state, entry in registry.items():
        if charges is not None and entry.charge not in charges:
            continue
        reference_ids = [
            ref.input_file.stem
            for ref in entry.references
            if refs.include and (refs.ids is None or ref.input_file.stem in refs.ids)
        ]
        for group in ([""], reference_ids):
            names = requested
            if names is None:
                names = [name for s, r, name in stored if s == state and r in group]
            names = [name for name in dict.fromkeys(names) if name not in group_names]
            for reference_id in group:
                for name in names:
                    value = stored.get((state, reference_id, name), compound_dir.PROPERTY_NAN_TEXT)
                    records.append((None, (state, reference_id, name, value)))

    states_by_charge: dict[int, list[str]] = {}
    for state, entry in registry.items():
        states_by_charge.setdefault(entry.charge, []).append(state)
    labels = {
        charge: compound_dir.state_group_label(states)
        for charge, states in states_by_charge.items()
    }
    for label in dict.fromkeys(s for s, _, _ in stored):
        if compound_dir.STATE_GROUP_SEPARATOR in label and label not in labels.values():
            _logger.warning(
                f"Skipping stored state group '{label}' of {cpd_dir.cpd_name}: it is not the "
                f"group of all registered states of one charge"
            )
    for charge in sorted(labels):
        if charges is not None and charge not in charges:
            continue
        label = labels[charge]
        is_group = compound_dir.STATE_GROUP_SEPARATOR in label
        stored_names = [
            name
            for s, r, name in stored
            if s == label and r == "" and (is_group or name in group_names)
        ]
        names = stored_names
        if requested is not None:
            names = [name for name in requested if name in group_names or name in stored_names]
        for name in dict.fromkeys(names):
            if name not in group_names:
                _logger.warning(
                    f"Property '{name}' of state group '{label}' is not listed in "
                    f"summary_options.charge_groups.properties; one-state groups of other "
                    f"compounds then report it as a state column"
                )
            value = stored.get((label, "", name), compound_dir.PROPERTY_NAN_TEXT)
            records.append((charge, (label, "", name, value)))
    return records


def _transition_label(info: compound_dir.PkaInfo) -> str:
    separator = compound_dir.PKA_STATES_SEPARATOR
    return f"{separator.join(info.parent_states)} -> {separator.join(info.child_states)}"


def _pka_columns(cpd_dir: compound_dir.CpdDir, options: PkaSelection) -> dict[str, object]:
    """Rank finite pKas separately per method: acidic ascending, basic descending."""
    ranked: dict[tuple[str, str], list[compound_dir.PkaInfo]] = {}
    for info in cpd_dir.get_all_pka_info():
        if options.methods is not None and info.method not in options.methods:
            continue
        kind = {"ACID": "acidic", "BASE": "basic"}.get(info.pka_type.upper()[:4])
        if kind is None or not math.isfinite(info.pka_value):
            _logger.warning(
                f"Omitting {info.method} {info.pka_type} pKa {info.pka_value} "
                f"({_transition_label(info)}) from the ranked summary"
            )
            continue
        ranked.setdefault((info.method, kind), []).append(info)

    columns: dict[str, object] = {}
    for (method, kind), infos in ranked.items():
        infos.sort(key=lambda info: info.pka_value, reverse=kind == "basic")
        for rank, info in enumerate(infos, start=1):
            columns[f"{method} {kind} pKa {rank}"] = info.pka_value
            columns[f"{method} {kind} pKa {rank} states"] = _transition_label(info)
    return columns


def _add_column(columns: dict[str, str], name: str, value: str) -> None:
    if name in columns:
        raise ValueError(
            f"Summary column '{name}' would be generated twice; rename the conflicting "
            f"state, property, or pKa method"
        )
    columns[name] = value


def _scalar_components(column: str, value: str) -> list[tuple[str, str]]:
    """Split a JSON-serialised array or mapping into one scalar cell per component.

    Components are named by appending their index (0-based) or key per nesting level,
    e.g. ``state_N_vec_mean_0`` or ``state_N_matrix_mean_1_0``. Other values, including
    text that is not a JSON array or mapping, are returned unchanged as one cell.
    """
    if not value.startswith(("[", "{")):
        return [(column, value)]
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return [(column, value)]
    components: list[tuple[str, str]] = []

    def flatten(name: str, item: object) -> None:
        if isinstance(item, list):
            for index, element in enumerate(item):
                flatten(f"{name}_{index}", element)
        elif isinstance(item, dict):
            for key, element in item.items():
                flatten(f"{name}_{key}", element)
        else:
            components.append((name, compound_dir.serialize_property_value(item)))

    flatten(column, parsed)
    return components


def _state_roles(registry: dict[str, compound_dir.RegistryEntry]) -> dict[str, str]:
    """Map every registered state to its numbered chemical role (``N``, ``ZH``, ``A2``, ...)."""
    states_by_role: dict[str, list[str]] = {}
    for state, entry in registry.items():
        mol = Chem.MolFromSmiles(entry.smiles)
        if mol is None:
            raise ValueError(f"Cannot parse the SMILES of state '{state}': {entry.smiles}")
        if Chem.GetFormalCharge(mol) != 0:
            role = get_charge_suffix(mol).lstrip("_")
        elif utils.has_ionic_centers(mol):
            role = ZWITTERION_ROLE
        else:
            # Includes bond-local charge separation such as nitro groups.
            role = NEUTRAL_ROLE

        states_by_role.setdefault(role, []).append(state)
    roles: dict[str, str] = {}
    for role, states in states_by_role.items():
        for number, state in enumerate(sorted(states), start=1):
            roles[state] = role if number == 1 else f"{role}{number}"
    return roles


def _charge_prefix(charge: int) -> str:
    return "" if charge == 0 else f"charge_{charge:+d}_"


def _wide_columns(
    records: list[ScopedRecord],
    registry: dict[str, compound_dir.RegistryEntry],
    pka_columns: dict[str, object],
) -> dict[str, str]:
    roles = _state_roles(registry) if records else {}
    reference_numbers = {
        (state, ref.input_file.stem): number
        for state, entry in registry.items()
        for number, ref in enumerate(entry.references, start=1)
    }
    columns: dict[str, str] = {}
    # Charge-group columns first, then state and reference columns.
    ordered = sorted(records, key=lambda record: record[0] is None)
    for charge, (state, reference_id, name, value) in ordered:
        if charge is not None:
            column = f"{_charge_prefix(charge)}{name}"
            companion, provenance = f"{column}.states", state
        elif reference_id:
            scope = f"state_{roles[state]}_reference_{reference_numbers[state, reference_id]}"
            column, companion, provenance = f"{scope}_{name}", f"{scope}.ids", reference_id
        else:
            scope = f"state_{roles[state]}"
            column, companion, provenance = f"{scope}_{name}", f"{scope}.states", state
        for component, component_value in _scalar_components(column, value):
            _add_column(columns, component, component_value)

        if companion not in columns:
            _add_column(columns, companion, provenance)
        elif columns[companion] != provenance:
            raise ValueError(f"Summary column '{companion}' would be generated twice")
    for name, value in pka_columns.items():
        _add_column(columns, name, compound_dir.serialize_property_value(value))
    return columns


def run_job(cpd_dir: compound_dir.CpdDir, options: SummaryOptions) -> None:
    """Rebuild and replace both summaries of a compound directory."""
    _logger.info(f"Summarizing {cpd_dir.cpd_name} with options {options.model_dump()}")
    records = build_summary_records(cpd_dir, options)
    wide = _wide_columns(
        records,
        cpd_dir.registry_handler.get_registry(),
        _pka_columns(cpd_dir, options.pka) if options.pka.include else {},
    )
    compound_dir.write_property_table(
        pd.DataFrame(
            [record for _charge, record in records],
            columns=list(compound_dir.PROPERTY_TABLE_COLUMNS),
            dtype=str,
        ),
        cpd_dir.summary_csv,
    )
    wide_file = cpd_dir.summary_wide_csv
    if wide:
        pd.DataFrame([wide], dtype=str).to_csv(wide_file, index=False)
    else:
        wide_file.unlink(missing_ok=True)
        _logger.warning(f"Nothing selected for the wide summary of {cpd_dir.cpd_name}; removed it")
    _logger.info(f"Wrote {len(records)} long rows and {len(wide)} wide columns")


def run_local(config: SummarizeInterfaceConfig) -> None:
    """Process selected compounds, then fail explicitly if any summary failed."""
    cpd_dirs = extract_cpd_dirs(config.input)
    if not cpd_dirs:
        _logger.warning("No compound directories found to summarize")
        return
    failed: list[str] = []
    try:
        for cpd_dir in cpd_dirs:
            cpd_dir.log_dir.mkdir(parents=True, exist_ok=True)
            task_files.change_log_file(
                cpd_dir.log_dir / "summarize.log",
                filemode="a",
                level=logging.DEBUG if config.verbose else logging.INFO,
                format="%(asctime)s, %(name)s, %(levelname)s: %(message)s (%(filename)s:%(lineno)s)",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            try:
                run_job(cpd_dir, config.summary_options)
            except (ValueError, OSError) as exc:
                _logger.error(f"Summarizing {cpd_dir.cpd_name} failed: {exc}")
                failed.append(cpd_dir.cpd_name)
    finally:
        task_files.close_task_log_handler()
    if failed:
        raise SystemExit(f"Summarizing failed for compound directories: {failed}")


def main(
    argv: list[str] | None = None,
    config: SummarizeInterfaceConfig | None = None,
    log_file: Path | None = None,
) -> None:
    """Main entry point for the summarize CLI."""
    if config is None:
        config = load_config(argv=argv)
    apply_software_config(config.software_config)
    setup_logging(verbose=config.verbose, log_file=log_file)
    run_local(config)


if __name__ == "__main__":
    main()
