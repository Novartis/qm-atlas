import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from filelock import FileLock
from pandas.errors import ParserError
from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from qm_atlas.command_line.file_interface import input_check
from qm_atlas.utils import has_macrocycle

_logger = logging.getLogger(__name__)

COL_NAME = "name"
COL_SMILES = "smiles"
DEFAULT_SEP = ","

# RDKit property used to carry the parent-compound grouping key from input
# readers to the compound-directory creation step.  When set, all molecules
# sharing the same value are registered as multiple states in a single
# compound directory whose name equals this key.
PARENT_KEY_PROP = "_qm_atlas_parent_key"
REJECTION_REASON_PROP = "_qm_atlas_rejection_reason"
INPUT_TABLE_FILE = "input_table.csv"
INPUT_TABLE_COLUMNS = (
    "Input_Kind",
    "Source_File",
    "Source_Record",
    "Original_Name",
    "Normalized_Name",
    "Compound_Directory",
    "State_Name",
    "Reference_ID",
    "Status",
    "Error",
)
INPUT_KIND_STATE = "state"
INPUT_KIND_REFERENCE = "reference"
STATUS_REGISTERED = "registered"
STATUS_REUSED = "reused"
STATUS_REJECTED = "rejected"
STATUS_UNREADABLE = "unreadable"
STATUS_UNMAPPED = "unmapped"
STATUS_CONFLICT = "conflict"
STATUS_FAILED = "failed"


@dataclass
class InputOccurrence:
    """Provenance of one original input record or unreadable input source.

    ``mol``/``conf_id`` locate the record in the (possibly merged) molecule;
    ``record_mol`` keeps a merged record's own molecule, name, and metadata.
    """

    source_file: Path | None
    source_record: int | None = None
    original_name: str = ""
    normalized_name: str = ""
    compound_directory: str = ""
    state_name: str = ""
    reference_id: str = ""
    status: str = ""
    error: str = ""
    mol: Chem.Mol | None = field(default=None, repr=False)
    conf_id: int | None = None
    record_mol: Chem.Mol | None = field(default=None, repr=False)

    def mark(self, status: str, error: str = "") -> None:
        self.status, self.error = status, error

    def to_row(self, input_kind: str) -> list[str]:
        values = [
            input_kind,
            self.source_file,
            self.source_record,
            self.original_name,
            self.normalized_name,
            self.compound_directory,
            self.state_name,
            self.reference_id,
            self.status,
            self.error,
        ]
        return ["" if value is None else str(value) for value in values]


def append_input_table(
    results_dir: Path, input_kind: str, occurrences: list[InputOccurrence]
) -> Path:
    """Append provenance under a file lock, creating the header when absent."""
    table = Path(results_dir) / INPUT_TABLE_FILE
    with FileLock(table.with_suffix(".csv.lock")):
        is_new = not table.is_file() or table.stat().st_size == 0
        if not is_new:
            with open(table, newline="", encoding="utf-8") as handle:
                header = next(csv.reader(handle), [])
            if header != list(INPUT_TABLE_COLUMNS):
                raise ValueError(
                    f"Input table {table} has columns {header}; expected "
                    f"{list(INPUT_TABLE_COLUMNS)}. Move it aside before importing."
                )
        with open(table, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            if is_new:
                writer.writerow(INPUT_TABLE_COLUMNS)
            writer.writerows(occurrence.to_row(input_kind) for occurrence in occurrences)
    return table


class InputConfig(BaseModel):
    """Configuration for reading input files and creating compound directories.

    Attributes:
        override_input_checks: Skip validation checks on molecules
        csv_col_name: CSV column name for molecule names
        csv_col_smiles: CSV column name for SMILES strings
        csv_sep: CSV separator character
        max_heavy_atoms: Maximum number of heavy atoms in the molecule
        max_molecular_weight: Maximum molecular weight of the molecule
        max_unassigned_stereo_centers: Maximum number of unassigned stereocenters
        metals: List of heavy metals to ignore
        require_hydrogens: If True, ignore molecules that do not contain hydrogens
        require_3d: If True, ignore molecules that do not have 3D coordinates
    """

    override_input_checks: bool = Field(
        default=False,
        description="Skip validation checks on molecules (heavy atoms, molecular weight, stereocenters)",
    )
    csv_col_name: str = Field(default=COL_NAME, description="CSV column name for molecule names")
    csv_col_smiles: str = Field(
        default=COL_SMILES, description="CSV column name for SMILES strings"
    )
    csv_sep: str = Field(default=DEFAULT_SEP, description="CSV separator character")
    parent_col: str | None = Field(
        default=None,
        description=(
            "Optional CSV column whose value groups rows into a single parent compound. "
            "All rows sharing the same value are registered as separate states in the "
            "same compound directory (directory name = parent value). When unset, each "
            "row becomes its own compound."
        ),
    )
    parent_property: str | None = Field(
        default=None,
        description=(
            "Optional SDF property whose value groups records into a single parent "
            "compound. Same semantics as parent_col but for SDF inputs. When unset, "
            "each unique structure becomes its own compound."
        ),
    )
    detect_states: bool = Field(
        default=False,
        description=(
            "Automatically detect tautomers and protonation states belonging to the "
            "same compound and group them into a single compound directory. Each "
            "molecule is neutralised and its canonical tautomer is computed; molecules "
            "that share the same canonical tautomer are grouped under the first "
            "molecule's name. Has no effect when parent_col or parent_property is set."
        ),
    )
    max_heavy_atoms: int = Field(
        default=60,
        description="Maximum number of heavy atoms in the molecule",
    )
    max_molecular_weight: float = Field(
        default=900.0,
        description="Maximum molecular weight of the molecule",
    )
    max_unassigned_stereo_centers: int = Field(
        default=2,
        description="Maximum number of unassigned stereocenters",
    )
    require_hydrogens: bool = Field(
        default=False,
        description="If True, ignore molecules that do not contain hydrogens",
    )
    require_3d: bool = Field(
        default=False,
        description="If True, ignore molecules that do not have 3D coordinates",
    )


def sanitize_mol(mol: Chem.Mol):
    # sanitization hack as long as there is a bug in rdkit about nitrogens in
    # macrocycles
    # TODO: remove once rdkit bug is fixed.
    if has_macrocycle(mol):
        sanitize_flag = (
            Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_CLEANUPCHIRALITY
        )
    else:
        sanitize_flag = Chem.SanitizeFlags.SANITIZE_ALL
    Chem.SanitizeMol(mol, sanitize_flag)

    # make sure stereochemistry of the input molecule is captured
    Chem.AssignStereochemistry(mol)
    Chem.SetDoubleBondNeighborDirections(mol, mol.GetConformer())
    Chem.AssignAtomChiralTagsFromStructure(mol, replaceExistingTags=False)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)


def validate_and_filter_molecules(
    mols: list[Chem.Mol],
    input_config: InputConfig,
) -> list[Chem.Mol]:
    """Filter out molecules that fail validation checks.

    Args:
        mols: List of molecules to validate
        input_config: Configuration for input validation

    Returns:
        List of valid molecules
    """
    valid_mols = []

    for mol in mols:
        if mol is None:
            continue

        reason = input_check.ignore_molecule(
            mol,
            max_heavy_atoms=input_config.max_heavy_atoms,
            max_molecular_weight=input_config.max_molecular_weight,
            max_unassigned_stereo_centers=input_config.max_unassigned_stereo_centers,
            override_checks=input_config.override_input_checks,
            require_hydrogens=input_config.require_hydrogens,
            require_3d=input_config.require_3d,
        )

        if reason is not None:
            mol_name = mol.GetProp("_Name") if mol.HasProp("_Name") else "Unknown"
            _logger.warning(f"Ignoring molecule {mol_name}: {reason}")
            mol.SetProp(REJECTION_REASON_PROP, str(reason))
            continue

        valid_mols.append(mol)

    return valid_mols


def has_name(mol: Chem.Mol) -> bool:
    """checks whether a molecule has a name. Note that molecules read from sdf
    files have an empty name if the respective field is not set,
    but mol.HasProp("_Name") evaluates to 1.

    Args:
        mol (Chem.Mol): The molecule

    Returns:
        (bool)
    """

    if not mol.HasProp("_Name"):
        return False

    if len(mol.GetProp("_Name")) == 0:
        return False

    return True


def assign_name(mols: list[Chem.Mol], name: str) -> list[Chem.Mol]:
    if len(mols) > 1:
        _logger.error("Cannot assign name from filename for multi-molecule sdf files.")
        _logger.error("Continue with sdf header names")
        return mols

    mol = mols[0]
    mol.SetProp("_Name", name)
    return [mol]


def _get_neutral_canonical_tautomer_smiles(mol: Chem.Mol) -> str | None:
    """Return the canonical SMILES of the neutral canonical tautomer.

    The molecule is stripped of explicit hydrogens and conformers, neutralised,
    then tautomer-canonicalised.  Returns *None* if any step fails.

    Args:
        mol: Input molecule (not modified).

    Returns:
        Canonical SMILES string, or *None* on failure.
    """
    try:
        # Work on topology only: strip explicit H and remove 3-D coordinates
        mol_2d = Chem.RemoveAllHs(mol, sanitize=False)
        mol_2d = Chem.RWMol(mol_2d)
        mol_2d.RemoveAllConformers()
        Chem.SanitizeMol(mol_2d)

        # Neutralise charges to treat different protonation states as equivalent
        neutral = rdMolStandardize.Uncharger().uncharge(mol_2d)

        # Canonicalise tautomer
        canonical = rdMolStandardize.TautomerEnumerator().Canonicalize(neutral)

        return Chem.MolToSmiles(canonical, isomericSmiles=True, canonical=True)
    except Exception:
        return None


def detect_and_assign_parent_keys(mols: list[Chem.Mol]) -> list[Chem.Mol]:
    """Assign :data:`PARENT_KEY_PROP` by grouping tautomers and protonation states.

    Each molecule is neutralised and its canonical tautomer is computed.  All
    molecules that share the same canonical tautomer SMILES are grouped under
    the same parent key (the ``_Name`` of the first molecule encountered for
    that tautomer).  Molecules whose canonical tautomer cannot be determined
    are left unchanged and will be treated as standalone compounds.

    Args:
        mols: List of molecules (modified in-place).

    Returns:
        The same list with :data:`PARENT_KEY_PROP` set on grouped molecules.
    """
    canonical_to_parent: dict[str, str] = {}

    for mol in mols:
        mol_name = mol.GetProp("_Name")
        canonical_smiles = _get_neutral_canonical_tautomer_smiles(mol)

        if canonical_smiles is None:
            _logger.warning(
                f"Could not determine canonical tautomer for '{mol_name}'; "
                "treating it as a standalone compound."
            )
            continue

        if canonical_smiles not in canonical_to_parent:
            canonical_to_parent[canonical_smiles] = mol_name

        mol.SetProp(PARENT_KEY_PROP, canonical_to_parent[canonical_smiles])

    return mols


def read_input_sdf(
    sdf_file: Path,
    parent_property: str | None = None,
    occurrences: list[InputOccurrence] | None = None,
) -> list[Chem.Mol]:
    """reads in an sdf file with mulitple conformers provided for each molecule.
        Recognizing that a new entry in the sdf file is a different conformation
        of the same molcule is based on the name or the SMILES.

    Args:
        sdf_file (Path):
            The sdf file to read.
        parent_property (str | None):
            Optional SDF property name. When set, each record's value for this
            property is attached to the resulting mol as :data:`PARENT_KEY_PROP`
            so that downstream grouping creates one compound directory per
            parent value.

    Returns:
        List[Chem.Mol]: A list of rdkit molecules with multiple conformations each.
    """

    path_str = str(sdf_file.resolve())
    mol_from_smiles = dict()
    name_from_smiles = dict()
    records: list[InputOccurrence] = [] if occurrences is None else occurrences
    first_record = len(records)

    try:
        with Chem.SDMolSupplier(path_str, removeHs=False, sanitize=False) as supplier:
            for idx, mol in enumerate(supplier):
                occurrence = InputOccurrence(sdf_file.resolve(), source_record=idx + 1)
                records.append(occurrence)
                if mol is None:
                    _logger.error(f"Could not parse record {idx} in {sdf_file}; skipping it.")
                    occurrence.mark(STATUS_UNREADABLE, "Could not parse SDF record")
                    continue

                occurrence.original_name = mol.GetProp("_Name") if has_name(mol) else ""
                record_name = occurrence.original_name or f"{sdf_file.stem}:{idx}"
                try:
                    sanitize_mol(mol)
                except Chem.rdchem.MolSanitizeException as exc:
                    _logger.error(
                        f"Could not sanitize record {record_name} (index {idx}) in "
                        f"{sdf_file}: {exc}. Skipping this compound."
                    )
                    occurrence.mark(STATUS_UNREADABLE, f"Could not sanitize SDF record: {exc}")
                    continue

                new_mol_name = make_name_compatible(record_name)
                occurrence.normalized_name = new_mol_name
                smiles = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
                if smiles in mol_from_smiles:
                    occurrence.mol = mol_from_smiles[smiles]
                    occurrence.conf_id = occurrence.mol.AddConformer(
                        mol.GetConformer(), assignId=True
                    )
                    occurrence.record_mol = mol
                    prev_name = name_from_smiles[smiles]
                    if new_mol_name != prev_name:
                        _logger.warning(
                            f"Structures {new_mol_name} and {prev_name} are identical. Merged with name {prev_name}"
                        )
                    continue

                mol.SetProp("_Name", new_mol_name)

                if parent_property is not None:
                    if not mol.HasProp(parent_property):
                        _logger.warning(
                            f"SDF record {new_mol_name} in {sdf_file} is missing the "
                            f"parent property '{parent_property}'; treating it as a "
                            f"standalone compound."
                        )
                    else:
                        parent_key = make_name_compatible(str(mol.GetProp(parent_property)))
                        mol.SetProp(PARENT_KEY_PROP, parent_key)

                mol_from_smiles[smiles] = mol
                name_from_smiles[smiles] = new_mol_name
                occurrence.mol = mol
                occurrence.conf_id = mol.GetConformer().GetId()

    except OSError:
        error = f"Could not read sdf file {sdf_file}. Please check the file and try again."
        _logger.error(error)
        for occurrence in records[first_record:]:
            occurrence.mark(STATUS_UNREADABLE, error)
        if len(records) == first_record:
            records.append(
                InputOccurrence(sdf_file.resolve(), status=STATUS_UNREADABLE, error=error)
            )
        return list()

    return list(mol_from_smiles.values())


def _cell(value) -> str:
    """Treat omitted cells in short CSV rows as empty text."""
    return value if isinstance(value, str) else ""


def read_input_csv(
    file: Path,
    col_name: str = COL_NAME,
    col_smiles: str = COL_SMILES,
    sep: str = DEFAULT_SEP,
    parent_col: str | None = None,
    occurrences: list[InputOccurrence] | None = None,
) -> list[Chem.Mol]:
    """Read CSV file and return a list of RDKit molecule objects.

    When *parent_col* is provided, the value of that column is attached to
    each returned mol as :data:`PARENT_KEY_PROP` so downstream code can group
    rows that share the same parent compound.
    """

    options = dict(
        sep=sep,
        engine="python",
        skipinitialspace=True,  # skip spaces after delimiter
        skip_blank_lines=True,
    )

    usecols = [col_name, col_smiles]
    if parent_col is not None and parent_col not in usecols:
        usecols.append(parent_col)

    try:
        mol_df: pd.DataFrame = pd.read_csv(  # type: ignore
            file, usecols=usecols, dtype=str, keep_default_na=False, **options
        )
    except (FileNotFoundError, ValueError, UnicodeDecodeError, ParserError) as e:
        _logger.error(f"Error reading CSV file {file}: {e}")
        if occurrences is not None:
            occurrences.append(
                InputOccurrence(Path(file).resolve(), status=STATUS_UNREADABLE, error=str(e))
            )
        return list()

    mols = []
    for record, (_, row) in enumerate(mol_df.iterrows(), start=1):
        name = _cell(row[col_name])
        smiles = _cell(row[col_smiles]).strip()
        occurrence = InputOccurrence(Path(file).resolve(), record, name)
        if occurrences is not None:
            occurrences.append(occurrence)
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            error = f"Could not parse SMILES: '{smiles}'"
            _logger.warning(f"{error} (row {record} in {file})")
            occurrence.mark(STATUS_UNREADABLE, error)
            continue

        occurrence.normalized_name = make_name_compatible(occurrence.original_name)
        occurrence.mol = mol
        mol.SetProp("_Name", occurrence.normalized_name)
        if parent_col is not None:
            parent_value = _cell(row[parent_col])
            if parent_value.strip() == "":
                _logger.warning(
                    f"Row for {name} in {file} is missing a value in parent "
                    f"column '{parent_col}'; treating it as a standalone compound."
                )
            else:
                mol.SetProp(PARENT_KEY_PROP, make_name_compatible(parent_value))
        mols.append(mol)

    return mols


def get_molecules_from_directory(
    dir_path: Path,
    config: InputConfig,
    occurrences: list[InputOccurrence] | None = None,
) -> list[Chem.Mol]:
    """Read molecules from all SDF and CSV files in a directory.

    Args:
        dir_path: Directory path
        config: InputConfig with CSV column names and separator

    Returns:
        List of RDKit molecule objects
    """
    mols = []

    # Read all SDF files
    for sdf_file in dir_path.glob("*.sdf"):
        mols.extend(read_input_sdf(sdf_file, config.parent_property, occurrences))

    # Read all CSV files
    for csv_file in dir_path.glob("*.csv"):
        mols.extend(
            read_input_csv(
                csv_file,
                col_name=config.csv_col_name,
                col_smiles=config.csv_col_smiles,
                sep=config.csv_sep,
                parent_col=config.parent_col,
                occurrences=occurrences,
            )
        )

    return mols


def read_all_molecules(
    input_paths: list[Path],
    config: InputConfig,
    occurrences: list[InputOccurrence] | None = None,
    per_occurrence: bool = False,
) -> list[Chem.Mol]:
    """Read all molecules from input files and directories.

    Args:
        input_paths: List of input file or directory paths
        config: InputConfig with CSV column names and validation options

    Returns:
        List of validated RDKit molecule objects
    """
    if per_occurrence and occurrences is None:
        raise ValueError("read_all_molecules(per_occurrence=True) requires an occurrences list")
    all_mols = []
    first_record = len(occurrences) if occurrences is not None else 0

    for input_path in input_paths:
        input_path = Path(input_path)

        if input_path.is_dir():
            _logger.info(f"Reading molecules from directory: {input_path}")
            mols = get_molecules_from_directory(input_path, config, occurrences)
        elif input_path.suffix == ".sdf":
            _logger.info(f"Reading molecules from file: {input_path}")
            mols = read_input_sdf(input_path, config.parent_property, occurrences)
        elif input_path.suffix == ".csv":
            _logger.info(f"Reading molecules from file: {input_path}")
            mols = read_input_csv(
                input_path,
                col_name=config.csv_col_name,
                col_smiles=config.csv_col_smiles,
                sep=config.csv_sep,
                parent_col=config.parent_col,
                occurrences=occurrences,
            )
        else:
            _logger.warning(f"Input path could not be read: {input_path}")
            if occurrences is not None:
                occurrences.append(
                    InputOccurrence(input_path, status=STATUS_UNREADABLE, error="Unsupported path")
                )
            continue

        all_mols.extend(mols)

    if per_occurrence:
        records = [
            o for o in (occurrences or [])[first_record:] if o.mol is not None and not o.status
        ]
        own_mols = [o.mol if o.record_mol is None else o.record_mol for o in records]
        valid_ids = {id(mol) for mol in validate_and_filter_molecules(own_mols, config)}
        for occurrence, mol in zip(records, own_mols):
            if id(mol) not in valid_ids:
                occurrence.mark(STATUS_REJECTED, mol.GetProp(REJECTION_REASON_PROP))
        return [mol for mol in own_mols if id(mol) in valid_ids]

    filtered_mols = validate_and_filter_molecules(
        all_mols,
        config,
    )

    kept = {id(mol) for mol in filtered_mols}
    for occurrence in (occurrences or [])[first_record:]:
        if occurrence.mol is not None and not occurrence.status and id(occurrence.mol) not in kept:
            occurrence.mark(STATUS_REJECTED, occurrence.mol.GetProp(REJECTION_REASON_PROP))

    if config.detect_states and config.parent_col is None and config.parent_property is None:
        _logger.info("Auto-detecting tautomers and protonation states for grouping.")
        filtered_mols = detect_and_assign_parent_keys(filtered_mols)

    return filtered_mols


def make_name_compatible(mol_name: str) -> str:
    """makes a molecule name compatible with the expectations of the workflow.
    There are three rules:
    1. The name should not contain any spaces.
    2. The name must not contain _c, as this is used to indicate the conformations
    which are generated by the workflow.
    3. The name must not contain #, this creates problems in cosmotherm calculations.

    Args:
        mol_name (str): The name of the molecule

    Returns:
        str: The compatible name.
    """

    new_name = mol_name.replace(" ", "_")
    new_name = new_name.replace("_c", "_C")
    new_name = new_name.replace("#", "_number")
    if new_name != mol_name:
        _logger.warning(f"Name {mol_name} contains spaces, _c, or #. Replacing with {new_name}")
    return new_name
