"""Write compound-local long and wide summaries of stored properties and pKas.

``summary.csv`` lists the selected state/reference properties with the
columns ``State_Name,Reference_ID,Property_Name,Property_Value``. ``summary_wide.csv``
has one row with ``<state>.<property>`` columns, ``<state>.reference.<property>`` columns
plus aligned ``.ids`` companions (several references packed as ``a | b`` in registry
order), and finite pKas ranked per method (acidic ascending, basic descending). Both
files are rebuilt from the source tables on every run; nothing is recalculated.
Filters combine with logical AND; pKa selection does not depend on the state filter.
"""

import logging
import math
from pathlib import Path
from typing import Literal

import pandas as pd
from jsonargparse import ActionConfigFile, ArgumentParser  # type: ignore[attr-defined]
from pydantic import BaseModel, ConfigDict, Field, field_validator

from qm_atlas.command_line.base_config import (
    CalculationInput,
    apply_software_config,
    extract_cpd_dirs,
    setup_logging,
)
from qm_atlas.command_line.file_interface import compound_dir, task_files

_logger = logging.getLogger(__name__)
COMMAND = "qm-atlas summarize"
PACKED_SEPARATOR = f" {compound_dir.PKA_STATES_SEPARATOR} "
SummaryRecord = tuple[str, str, str, str]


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


class PkaSelection(_Options):
    include: bool = Field(default=True, description="Rank pKas into the wide summary")
    methods: list[str] | None = Field(
        default=None, description="pKa methods to include; all methods when omitted"
    )


class SummaryOptions(_Options):
    states: StateSelection = Field(default_factory=StateSelection)
    properties: PropertySelection = Field(default_factory=PropertySelection)
    references: ReferenceSelection = Field(default_factory=ReferenceSelection)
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
        description="Summarize Workflow — Write long and wide summaries per compound directory.",
        env_prefix="qm_atlas_SUMMARIZE_",
    )
    parser.add_argument("--config", action=ActionConfigFile, help="Path to YAML config file")
    parser.add_class_arguments(SummarizeInterfaceConfig)
    args = parser.parse_args(argv)
    return SummarizeInterfaceConfig(**parser.instantiate_classes(args))


def build_summary_records(
    cpd_dir: compound_dir.CpdDir, options: SummaryOptions
) -> list[SummaryRecord]:
    """Select the ``(state, reference_id, property, value)`` records of both summaries.

    Requested names are reported for every selected state and reference (``NaN`` if not
    stored). Otherwise the stored names of each state and of its selected references are
    used, reporting a reference lacking a sibling's value as ``NaN`` to keep alignment.
    """
    stored = {
        (state, ref, name): value
        for state, ref, name, value in cpd_dir.read_molecule_properties().itertuples(
            index=False, name=None
        )
    }
    registry = cpd_dir.registry_handler.get_registry()
    refs = options.references
    if refs.include and refs.ids is not None:
        known = {ref.input_file.stem for entry in registry.values() for ref in entry.references}
        for reference_id in dict.fromkeys(refs.ids):
            if reference_id not in known:
                _logger.warning(
                    f"Reference '{reference_id}' is not registered in {cpd_dir.cpd_name}; skipping it"
                )

    records: list[SummaryRecord] = []
    for state, entry in registry.items():
        if options.states.charges is not None and entry.charge not in options.states.charges:
            continue
        reference_ids = [
            ref.input_file.stem
            for ref in entry.references
            if refs.include and (refs.ids is None or ref.input_file.stem in refs.ids)
        ]
        for group in ([""], reference_ids):
            names = options.properties.names
            if names is None:
                names = [name for s, r, name in stored if s == state and r in group]
            for reference_id in group:
                for name in dict.fromkeys(names):
                    value = stored.get((state, reference_id, name), compound_dir.PROPERTY_NAN_TEXT)
                    records.append((state, reference_id, name, value))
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


def _wide_columns(records: list[SummaryRecord], pka_columns: dict[str, object]) -> dict[str, str]:
    columns: dict[str, str] = {}
    packed: dict[str, list[tuple[str, str]]] = {}
    for state, reference_id, name, value in records:
        if reference_id:
            packed.setdefault(f"{state}.reference.{name}", []).append((reference_id, value))
        else:
            _add_column(columns, f"{state}.{name}", value)
    for column, entries in packed.items():
        _add_column(columns, column, PACKED_SEPARATOR.join(value for _, value in entries))
        _add_column(columns, f"{column}.ids", PACKED_SEPARATOR.join(ref for ref, _ in entries))
    for name, value in pka_columns.items():
        _add_column(columns, name, compound_dir.serialize_property_value(value))
    return columns


def run_job(cpd_dir: compound_dir.CpdDir, options: SummaryOptions) -> None:
    """Rebuild and replace both summaries of a compound directory."""
    _logger.info(f"Summarizing {cpd_dir.cpd_name} with options {options.model_dump()}")
    records = build_summary_records(cpd_dir, options)
    wide = _wide_columns(
        records, _pka_columns(cpd_dir, options.pka) if options.pka.include else {}
    )
    compound_dir.write_property_table(
        pd.DataFrame(records, columns=list(compound_dir.PROPERTY_TABLE_COLUMNS), dtype=str),
        cpd_dir.dir / compound_dir.CSV_SUMMARY_LONG_FILE,
    )
    wide_file = cpd_dir.dir / compound_dir.CSV_SUMMARY_WIDE_FILE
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
