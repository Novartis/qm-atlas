Results directory and file formats
========================================

The ``results_directory`` is the working directory for a run. It contains one
subdirectory per compound, the input provenance table, and optional pipeline
logs and cluster-submission files. A compound directory can contain several
states, if the user has supplied multiple states to the read_input command or
called a command such as ``protonate``.

Files are written by the relevant commands. For example,
``read_input`` creates input structures and the registry, calculations create
results, ``summarize`` creates local summaries, and ``collect`` assembles exports.

Working directory layout
------------------------

An illustrative run with compound ``mol``, one state, and two references::

    results_directory/
        input_table.csv
        pipeline_<id>.log
        qm_atlas_submissions/
        log/
        mol/
            registry.json
            input/
                mol.sdf
            reference_conformations/
                mol_ref_0.sdf
                mol_ref_1.sdf
            results/
                mol_c0.sdf
                mol_c1.sdf
                mol_ref_0_opt_0.sdf
                mol_ref_1_opt_0.sdf
            log_files/
            trace_files/
            mol_properties.csv
            mol_conformer_properties.csv
            mol_pka.csv
            mol_solubility_screening.csv
            mol_cocrystal_screening.csv
            mol_representative.sdf
            mol_ref_0_representative.sdf
            mol_ref_1_representative.sdf
            summary.csv
            summary_wide.csv
        collected_results/
            ...

``pipeline_<id>.log``, ``qm_atlas_submissions/``, and root-level ``log/`` are
created as needed by pipeline execution or cluster submission.
Calculation-specific files, associated ``.cosmo`` files, and file-lock files
may also be present. The tree will depend on the configuration that was run.

Compound inputs, registry, and conformers
--------------------------------------------

* ``registry.json`` records each state's identity, SMILES, charge, input file,
  generated result files, and reference-input-to-optimized-result links.
  Registry paths are relative to the compound directory.
* ``input/<state>.sdf`` holds the imported structure and any merged input
  conformations. Identical structures merge within a single input SDF file.
  The :ref:`input-tracing` table retains every occurrence.
* ``reference_conformations/<state>_ref_<n>.sdf`` holds one registered reference
  input. Its filename stem is its ``Reference_ID``, for example ``mol_ref_0``.
  Every reference import allocates a new ID, even for an identical conformation.
* ``results/<state>_c<n>.sdf`` holds a generated result conformer.
  ``results/<Reference_ID>_opt_<n>.sdf`` holds an optimized reference result.
  One reference may have several optimized results, for example from different
  constraint settings. The SDFs carry calculated properties; scalar values may
  additionally appear in the conformer CSV.
* ``log_files/`` and ``trace_files/`` contain calculation logs and diagnostic
  files. They are separate from the collected export.

State names need not equal their compound directory name. Use the registry and
provenance table rather than guessing ownership from a filename prefix.

Property and screening tables
-----------------------------

The following tables are local to each compound and appear when relevant data
has been written:

.. list-table::
   :header-rows: 1
   :widths: 37 63

   * - Filename
     - Meaning
   * - ``<compound>_properties.csv``
     - State-wide and reference-specific properties in long form.
   * - ``<compound>_conformer_properties.csv``
     - Scalar properties per result conformer: ``Conformation`` followed by
       property columns.
   * - ``<compound>_pka.csv``
     - Detailed transitions: ``PKA_Type``, ``PKA_Value``, ``Method``,
       ``Parent_States``, ``Child_States``, and ``Atom_Index``. A transition side
       may contain multiple state names separated by ``|``.
   * - ``<compound>_solubility_screening.csv``
     - Solvent-screening results and conditions, including ``states``,
       ``calculation_type``, ``mode``, and ``references_json``. These references
       are reference-solubility settings, not reference conformations.
   * - ``<compound>_cocrystal_screening.csv``
     - Cocrystal-screening results with a ``states`` column naming participants.

The state/reference property table has exactly four columns::

    State_Name,Reference_ID,Property_Name,Property_Value
    mol,,cosmo_logp,2.1
    mol,mol_ref_0,strain,3.2
    mol,mol_ref_1,strain,NaN

An empty ``Reference_ID`` denotes a state-wide property. The triple
``(State_Name, Reference_ID, Property_Name)`` identifies a row: a later write
updates that value, otherwise it appends a row. Unavailable property values are
explicit ``NaN``; non-scalar properties retain their serialized representations.

.. _input-tracing:

Input provenance
----------------

``input_table.csv`` at the results root is appended to by ``read_input`` and
``add_reference_conformers``. It contains:

``Input_Kind, Source_File, Source_Record, Original_Name, Normalized_Name,
Compound_Directory, State_Name, Reference_ID, Status, Error``.

Each original occurrence has its own row, including merged, rejected, and
unreadable records. ``Source_Record`` is one-based within the source SDF or CSV
data rows. Use it with ``Source_File`` to distinguish repeated input names.
Destination fields remain empty when no mapping was established. See
:doc:`usage` for import and rerun behavior.

Representatives and summaries
-----------------------------

``aggregate_conformer_properties`` can optionally write a representative SDF.
This is not another registered result conformer and does not feed back into
subsequent conformer aggregation.

* With ``group_by: state``, the default filename is
  ``<state>_representative.sdf``.
* With ``group_by: reference``, each reference uses only its own optimized result
  pool and writes ``<Reference_ID>_representative.sdf``. The reference ID comes
  from the registry; users do not pass it separately.

``output_suffix`` changes the suffix. ``geometry_selection`` chooses the donor
conformer; aggregated properties are stamped onto that geometry. A rerun
refreshes unavailable outputs as ``NaN``. If no geometry can be selected, only
that group's owned stale representative is removed; other groups' files are
never removed or overwritten.

``summarize`` creates both local summary formats, without rerunning calculations:

* ``summary.csv`` uses the four-column property schema. It contains
  selected state/reference properties, not pKa transitions.
* ``summary_wide.csv`` contains one spreadsheet row. State-wide columns use
  ``<state>.<property>``; reference columns use
  ``<state>.reference.<property>`` and aligned ``.ids`` companions. Multiple
  reference values are packed as ``3.2 | NaN``, with IDs such as
  ``mol_ref_0 | mol_ref_1`` in the corresponding order.
  Finite pKas appear in method-qualified acidic/basic ranked columns, with
  companion transition columns. They are not averaged across states.

An empty property selection produces a header-only long summary. A wide summary
with no selected properties or pKas is removed rather than leaving stale data.

Collected output
----------------

Run the summary and collection stages after calculations and aggregation:

.. code-block:: bash

   qm-atlas summarize --input.results_directory ./results
   qm-atlas collect --input.results_directory ./results

The default collection target is ``results_directory/collected_results``;
``--output_directory`` can select another directory. It is flat::

    collected_results/
        <state>.sdf
        <state>_cosmo.zip
        <compound>_properties.csv
        <compound>_conformer_properties.csv
        <compound>_pka.csv
        <compound>_solubility_screening.csv
        <compound>_cocrystal_screening.csv
        all_conformer_properties.csv
        summary.csv
        summary_wide.csv
        input_table.csv

* ``<state>.sdf`` merges the state's generated and optimized-reference result
  conformers. ``<state>_cosmo.zip`` contains associated COSMO files when present.
  Representatives, raw reference inputs, registries, and calculation logs
  remain in the working compound directories; they are not added to the export.
* Per-compound source CSVs and the top-level input table are copied unchanged.
* ``all_conformer_properties.csv`` concatenates conformer property tables.
* The two summary files concatenate the summaries already saved by
  ``summarize``. Missing local summaries are logged and skipped, not regenerated.
  State/reference property exports are handled by ``summary.csv`` and
  ``summary_wide.csv``, not by an additional combined state-property table.
* Combined tables prepend ``Name`` identifying the compound directory. No
  SMILES columns are added. Different local selections are accepted with a
  union of columns: absent fields stay empty, while existing explicit ``NaN``
  values remain ``NaN``.
* Rerunning collection rebuilds combined tables and removes a previous combined
  table when none of its sources remain. The collected directory is not a
  replacement for the working results directory or a general cleanup of every
  previously copied file. Flat output-name collisions are errors before writing.
