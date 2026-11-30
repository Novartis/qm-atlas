"""Tests for the aggregate_conformer_properties CLI module."""

import json
import shutil

import numpy as np
import pytest
from conftest import RESOURCES  # pylint: disable=import-error
from context import create_homedir_tmp_path  # pylint: disable=import-error
from pydantic import ValidationError
from rdkit import Chem

from qm_atlas.command_line.base_config import CalculationInput
from qm_atlas.command_line.file_interface import compound_dir
from qm_atlas.command_line.pages import aggregate_conformer_properties
from qm_atlas.command_line.pages.aggregate_conformer_properties import (
    AggregateConformerPropertiesInterfaceConfig,
    AggregateConformerPropertiesOptions,
    BoltzmannMeanAggregation,
    MaxAggregation,
    MeanAggregation,
    MinAggregation,
    PropertyAggregationSpec,
    RepresentativeStructureOptions,
    main,
)
from qm_atlas.command_line.utils.conformer_selection import ConformerSelection, PropertyFilter
from qm_atlas.tasks.common import AtomBasedProperty, ScalarProperty, StringProperty, TensorProperty

GLYCINE_RESOURCE = RESOURCES / "cpd_dir_example" / "glycine"

HOMO = "tm_sp_HOMO(eV)"
ENERGY = "tm_sp_TotalEnergy(Ht)"


@pytest.fixture
def results_dir():
    """Copy the glycine compound directory into a fresh results directory."""
    tmp_path = create_homedir_tmp_path()
    results_directory = tmp_path / "results"
    results_directory.mkdir(parents=True, exist_ok=True)
    shutil.copytree(GLYCINE_RESOURCE, results_directory / "glycine")
    yield results_directory
    shutil.rmtree(tmp_path, ignore_errors=True)


def _sdf_scalar_values(files, property_name):
    values = []
    for sdf_file in files:
        with Chem.SDMolSupplier(str(sdf_file), removeHs=False) as supplier:
            mol = supplier[0]
        values.append(mol.GetDoubleProp(property_name))
    return values


def _molecule_row(cpd_dir, reference_id=""):
    mol_df = compound_dir.read_property_table(cpd_dir.molecule_csv)
    rows = mol_df[
        (mol_df[compound_dir.STATE_COLUMN] == "glycine")
        & (mol_df[compound_dir.REFERENCE_ID_COLUMN] == reference_id)
    ]
    return {
        name: compound_dir.parse_property_value(value)
        for name, value in zip(
            rows[compound_dir.PROPERTY_NAME_COLUMN], rows[compound_dir.PROPERTY_VALUE_COLUMN]
        )
    }


def _make_config(results_dir, options):
    return AggregateConformerPropertiesInterfaceConfig(
        input=CalculationInput(results_directory=results_dir),
        aggregate_options=options,
    )


def test_mean_written_to_molecule_csv(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    files = cpd_dir.get_result_files("glycine")
    expected = float(np.mean(_sdf_scalar_values(files, HOMO)))

    main(
        config=_make_config(
            results_dir,
            AggregateConformerPropertiesOptions(
                properties=[PropertyAggregationSpec(property_name=HOMO)],
            ),
        )
    )

    row = _molecule_row(cpd_dir)
    assert row[f"{HOMO}_mean"] == pytest.approx(expected)


def test_min_max_written_to_molecule_csv(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    files = cpd_dir.get_result_files("glycine")
    values = _sdf_scalar_values(files, HOMO)

    main(
        config=_make_config(
            results_dir,
            AggregateConformerPropertiesOptions(
                properties=[
                    PropertyAggregationSpec(
                        property_name=HOMO,
                        operations=[MinAggregation(), MaxAggregation()],
                    )
                ],
            ),
        )
    )

    row = _molecule_row(cpd_dir)
    assert row[f"{HOMO}_min"] == pytest.approx(min(values))
    assert row[f"{HOMO}_max"] == pytest.approx(max(values))


def test_boltzmann_mean_reads_weights_from_sdf(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    files = cpd_dir.get_result_files("glycine")

    # Set a uniform weight property directly on the result SDF files.
    for sdf_file in files:
        cpd_dir.add_properties_to_sdf(sdf_file, {"test_weight": ScalarProperty(1.0)})

    expected = float(np.mean(_sdf_scalar_values(files, HOMO)))

    main(
        config=_make_config(
            results_dir,
            AggregateConformerPropertiesOptions(
                properties=[
                    PropertyAggregationSpec(
                        property_name=HOMO,
                        operations=[BoltzmannMeanAggregation(weight_property="test_weight")],
                    )
                ],
            ),
        )
    )

    row = _molecule_row(cpd_dir)
    assert row[f"{HOMO}_boltzmann_mean"] == pytest.approx(expected)


def test_property_filter_keep_lowest(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    files = cpd_dir.get_result_files("glycine")
    energies = _sdf_scalar_values(files, ENERGY)
    homos = _sdf_scalar_values(files, HOMO)
    lowest_homo = homos[int(np.argmin(energies))]

    main(
        config=_make_config(
            results_dir,
            AggregateConformerPropertiesOptions(
                selection=ConformerSelection(
                    property_filters=[PropertyFilter(property_name=ENERGY, keep_lowest=1)]
                ),
                properties=[PropertyAggregationSpec(property_name=HOMO)],
            ),
        )
    )

    row = _molecule_row(cpd_dir)
    # Only the lowest-energy conformer contributes, so the mean equals its value.
    assert row[f"{HOMO}_mean"] == pytest.approx(lowest_homo)


def test_empty_selection_writes_nan(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")

    main(
        config=_make_config(
            results_dir,
            AggregateConformerPropertiesOptions(
                # No conformer has an energy this high, so the filter selects none.
                selection=ConformerSelection(
                    property_filters=[PropertyFilter(property_name=ENERGY, min_value=1e9)]
                ),
                properties=[
                    PropertyAggregationSpec(
                        property_name=HOMO,
                        operations=[MinAggregation(), MaxAggregation()],
                    )
                ],
            ),
        )
    )

    row = _molecule_row(cpd_dir)
    assert np.isnan(row[f"{HOMO}_min"])
    assert np.isnan(row[f"{HOMO}_max"])


def test_reference_results_source(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    ref_files = []
    for ref_input in cpd_dir.get_reference_inputs("glycine"):
        ref_files.extend(cpd_dir.get_reference_results("glycine", ref_input))
    expected = float(np.mean(_sdf_scalar_values(ref_files, HOMO)))

    main(
        config=_make_config(
            results_dir,
            AggregateConformerPropertiesOptions(
                selection=ConformerSelection(source="reference_results"),
                properties=[PropertyAggregationSpec(property_name=HOMO)],
            ),
        )
    )

    row = _molecule_row(cpd_dir)
    assert row[f"{HOMO}_mean"] == pytest.approx(expected)


def test_tensor_property_aggregated_elementwise(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    files = cpd_dir.get_result_files("glycine")

    # Give each conformer a distinct 3-vector tensor property.
    vectors = []
    for i, sdf_file in enumerate(files):
        vector = [float(i), float(i) + 1.0, float(i) + 2.0]
        vectors.append(vector)
        cpd_dir.add_properties_to_sdf(sdf_file, {"vec": TensorProperty(vector)})

    expected = np.mean(np.array(vectors), axis=0).tolist()

    main(
        config=_make_config(
            results_dir,
            AggregateConformerPropertiesOptions(
                properties=[PropertyAggregationSpec(property_name="vec", property_type="tensor")],
            ),
        )
    )

    row = _molecule_row(cpd_dir)
    assert json.loads(row["vec_mean"]) == pytest.approx(expected)


def test_representative_structure_disabled_by_default(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    main(
        config=_make_config(
            results_dir,
            AggregateConformerPropertiesOptions(
                properties=[PropertyAggregationSpec(property_name=HOMO)],
            ),
        )
    )

    assert not (cpd_dir.dir / "glycine_representative.sdf").exists()


def test_representative_structure_carries_atom_based_mean(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    files = cpd_dir.get_result_files("glycine")
    energies = _sdf_scalar_values(files, ENERGY)
    lowest_file = files[int(np.argmin(energies))]

    n_atoms = cpd_dir.extract_mol(files[0]).GetNumAtoms()

    # Give each conformer a distinct per-atom property.
    per_conformer_values = []
    for i, sdf_file in enumerate(files):
        values = [float(atom_idx + i) for atom_idx in range(n_atoms)]
        per_conformer_values.append(values)
        cpd_dir.add_properties_to_sdf(sdf_file, {"charges": AtomBasedProperty(values)})

    expected_mean = np.mean(np.array(per_conformer_values), axis=0)

    main(
        config=_make_config(
            results_dir,
            AggregateConformerPropertiesOptions(
                properties=[
                    PropertyAggregationSpec(property_name="charges", property_type="atom_based")
                ],
                representative_structure=RepresentativeStructureOptions(
                    enabled=True,
                    geometry_selection=ConformerSelection(
                        property_filters=[PropertyFilter(property_name=ENERGY, keep_lowest=1)]
                    ),
                ),
            ),
        )
    )

    representative_file = cpd_dir.dir / "glycine_representative.sdf"
    assert representative_file.exists()

    with Chem.SDMolSupplier(str(representative_file), removeHs=False) as supplier:
        rep_mol = supplier[0]

    # Geometry comes from the lowest-energy conformer.
    assert rep_mol.GetProp("Representative_Geometry_Source") == lowest_file.stem
    lowest_mol = cpd_dir.extract_mol(lowest_file)
    np.testing.assert_allclose(
        rep_mol.GetConformer().GetPositions(),
        lowest_mol.GetConformer().GetPositions(),
    )

    # Atom-based mean is stamped per atom and survives the SDF round-trip.
    read_back = AtomBasedProperty.from_mol(rep_mol, "charges_mean").get_property_value()
    np.testing.assert_allclose(read_back, expected_mean)


def test_missing_property_writes_nan(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    main(
        config=_make_config(
            results_dir,
            AggregateConformerPropertiesOptions(
                properties=[PropertyAggregationSpec(property_name="not_a_real_property")],
            ),
        )
    )

    assert np.isnan(_molecule_row(cpd_dir)["not_a_real_property_mean"])


def _add_reference(cpd_dir, result_files):
    reference_input = cpd_dir.registry_handler.add_reference_input("glycine")
    for source_file in result_files:
        target = cpd_dir.registry_handler.add_reference_result("glycine", reference_input)
        shutil.copyfile(source_file, target)
    return reference_input.stem


def _reference_files(cpd_dir, reference_id):
    return cpd_dir.get_reference_results(
        "glycine", cpd_dir.get_reference_input("glycine", reference_id)
    )


def test_reference_grouping_filters_within_each_reference(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    state_files = cpd_dir.get_result_files("glycine", include_references=False)
    ref1 = _add_reference(cpd_dir, state_files[:2])
    ref2 = _add_reference(cpd_dir, [])
    main(
        config=_make_config(
            results_dir,
            AggregateConformerPropertiesOptions(
                group_by="reference",
                selection=ConformerSelection(
                    source="reference_results",
                    property_filters=[PropertyFilter(property_name=ENERGY, keep_lowest=1)],
                ),
                properties=[
                    PropertyAggregationSpec(property_name=HOMO, operations=[MinAggregation()])
                ],
            ),
        )
    )
    output = f"{HOMO}_min"
    for reference_id in ("glycine_ref_0", ref1):
        files = _reference_files(cpd_dir, reference_id)
        lowest = int(np.argmin(_sdf_scalar_values(files, ENERGY)))
        expected = _sdf_scalar_values(files, HOMO)[lowest]
        assert _molecule_row(cpd_dir, reference_id)[output] == pytest.approx(expected)
    assert np.isnan(_molecule_row(cpd_dir, ref2)[output])
    assert output not in _molecule_row(cpd_dir)


def test_reference_grouping_requires_reference_results_source():
    with pytest.raises(ValidationError, match="reference_results"):
        AggregateConformerPropertiesOptions(
            group_by="reference", properties=[PropertyAggregationSpec(property_name=HOMO)]
        )


def test_missing_weight_only_invalidates_weighted_operation(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    files = cpd_dir.get_result_files("glycine")
    for sdf_file in files[1:]:
        cpd_dir.add_properties_to_sdf(sdf_file, {"test_weight": ScalarProperty(1.0)})
    operations = [MeanAggregation(), BoltzmannMeanAggregation(weight_property="test_weight")]
    main(
        config=_make_config(
            results_dir,
            AggregateConformerPropertiesOptions(
                properties=[PropertyAggregationSpec(property_name=HOMO, operations=operations)],
            ),
        )
    )
    row = _molecule_row(cpd_dir)
    assert row[f"{HOMO}_mean"] == pytest.approx(float(np.mean(_sdf_scalar_values(files, HOMO))))
    assert np.isnan(row[f"{HOMO}_boltzmann_mean"])


def test_reference_representatives_use_own_geometry(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    ref1 = _add_reference(
        cpd_dir, cpd_dir.get_result_files("glycine", include_references=False)[:1]
    )
    options = AggregateConformerPropertiesOptions(
        group_by="reference",
        selection=ConformerSelection(source="reference_results"),
        properties=[PropertyAggregationSpec(property_name=HOMO)],
        representative_structure=RepresentativeStructureOptions(
            enabled=True,
            geometry_selection=ConformerSelection(
                property_filters=[PropertyFilter(property_name=ENERGY, keep_lowest=1)]
            ),
        ),
    )
    aggregate_conformer_properties.run_job(cpd_dir, options)
    aggregate_conformer_properties.run_job(cpd_dir, options)
    for reference_id in ("glycine_ref_0", ref1):
        own_stems = {f.stem for f in _reference_files(cpd_dir, reference_id)}
        representative = cpd_dir.extract_mol(cpd_dir.dir / f"{reference_id}_representative.sdf")
        assert representative.GetProp("Representative_Geometry_Source") in own_stems
        assert (
            representative.GetProp(compound_dir.REPRESENTATIVE_REFERENCE_PROPERTY) == reference_id
        )
    assert not (cpd_dir.dir / "glycine_representative.sdf").exists()
    colliding = AggregateConformerPropertiesOptions(
        properties=[PropertyAggregationSpec(property_name=HOMO)],
        representative_structure=RepresentativeStructureOptions(
            enabled=True, output_suffix="_ref_0_representative"
        ),
    )
    with pytest.raises(ValueError, match="refusing to overwrite"):
        aggregate_conformer_properties.run_job(cpd_dir, colliding)


def test_operations_deserialized_from_dicts():
    spec = PropertyAggregationSpec(
        property_name=HOMO,
        operations=[
            {"operation": "mean"},
            {"operation": "min"},
            {"operation": "boltzmann_mean", "weight_property": "w"},
        ],
    )
    assert isinstance(spec.operations[0], MeanAggregation)
    assert isinstance(spec.operations[1], MinAggregation)
    assert isinstance(spec.operations[2], BoltzmannMeanAggregation)
    assert spec.operations[2].weight_property == "w"


# ===========================================================================
# YAML config round-trip
# ===========================================================================


def test_config_roundtrip(config_roundtrip):
    """Per-property aggregation specs with a discriminated ``operation`` union
    round-trip with non-default operations and property types."""
    _cfg, dump = config_roundtrip(
        aggregate_conformer_properties.load_config,
        {
            "aggregate_options": {
                "properties": [
                    {
                        "property_name": HOMO,
                        "property_type": "scalar",
                        "operations": [
                            {"operation": "boltzmann_mean", "weight_property": "w"},
                            {"operation": "min"},
                        ],
                    },
                    {
                        "property_name": "some_tensor",
                        "property_type": "tensor",
                        "operations": [{"operation": "std"}],
                    },
                ]
            }
        },
    )
    props = dump["aggregate_options"]["properties"]
    assert [p["property_type"] for p in props] == ["scalar", "tensor"]
    assert [o["operation"] for o in props[0]["operations"]] == ["boltzmann_mean", "min"]
    assert props[0]["operations"][0]["weight_property"] == "w"


@pytest.mark.parametrize(
    "properties",
    [
        [
            PropertyAggregationSpec(
                property_name=ENERGY,
                operations=[
                    MinAggregation(output_suffix="_result"),
                    MaxAggregation(output_suffix="_result"),
                ],
            )
        ],
        [
            PropertyAggregationSpec(
                property_name="a", operations=[MeanAggregation(output_suffix="_x")]
            ),
            PropertyAggregationSpec(
                property_name="a_x", operations=[MeanAggregation(output_suffix="")]
            ),
        ],
    ],
)
def test_duplicate_aggregate_output_names_rejected(properties):
    with pytest.raises(ValidationError, match="unique"):
        AggregateConformerPropertiesOptions(properties=properties)


def test_malformed_tensor_contributor_is_omitted(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    files = cpd_dir.get_result_files("glycine")
    vectors = [[float(i), 1.0] for i in range(len(files))]
    for sdf_file, vector in zip(files, vectors):
        cpd_dir.add_properties_to_sdf(sdf_file, {"vec": TensorProperty(vector)})
    cpd_dir.add_properties_to_sdf(files[0], {"vec": StringProperty('["bad", 2]')})
    main(
        config=_make_config(
            results_dir,
            AggregateConformerPropertiesOptions(
                properties=[PropertyAggregationSpec(property_name="vec", property_type="tensor")],
            ),
        )
    )
    expected = np.mean(np.array(vectors[1:]), axis=0).tolist()
    assert json.loads(_molecule_row(cpd_dir)["vec_mean"]) == pytest.approx(expected)


def test_failed_compound_exits_with_failure(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    cpd_dir.molecule_csv.write_text("State_Name,Value\nglycine,1\n")
    options = AggregateConformerPropertiesOptions(
        properties=[PropertyAggregationSpec(property_name=HOMO)]
    )
    with pytest.raises(SystemExit):
        main(config=_make_config(results_dir, options))


def _representative_options(**energy_filter):
    return AggregateConformerPropertiesOptions(
        properties=[PropertyAggregationSpec(property_name="e")],
        representative_structure=RepresentativeStructureOptions(
            enabled=True,
            geometry_selection=ConformerSelection(
                property_filters=[PropertyFilter(property_name=ENERGY, **energy_filter)]
            ),
        ),
    )


def test_representative_rerun_writes_nan_for_unavailable_aggregate(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    files = cpd_dir.get_result_files("glycine")
    representative_file = cpd_dir.dir / "glycine_representative.sdf"
    options = _representative_options(keep_lowest=1)
    for sdf_file in files:
        cpd_dir.add_properties_to_sdf(sdf_file, {"e": ScalarProperty(5.0)})
    aggregate_conformer_properties.run_job(cpd_dir, options)
    assert cpd_dir.extract_mol(representative_file).GetDoubleProp("e_mean") == pytest.approx(5.0)
    for sdf_file in files:
        cpd_dir.add_properties_to_sdf(sdf_file, {"e": StringProperty("unavailable")})
    aggregate_conformer_properties.run_job(cpd_dir, options)
    assert np.isnan(cpd_dir.extract_mol(representative_file).GetDoubleProp("e_mean"))


def test_representative_without_geometry_removes_only_owned_file(results_dir):
    cpd_dir = compound_dir.create_cpd_dir(results_dir / "glycine")
    representative_file = cpd_dir.dir / "glycine_representative.sdf"
    aggregate_conformer_properties.run_job(cpd_dir, _representative_options(keep_lowest=1))
    assert representative_file.exists()
    no_geometry = _representative_options(min_value=1e9)
    aggregate_conformer_properties.run_job(cpd_dir, no_geometry)
    assert not representative_file.exists()
    shutil.copyfile(cpd_dir.get_result_files("glycine")[0], representative_file)
    with pytest.raises(ValueError, match="refusing to overwrite or remove"):
        aggregate_conformer_properties.run_job(cpd_dir, no_geometry)
    assert representative_file.exists()
