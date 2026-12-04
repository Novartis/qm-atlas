Getting Started
===============

Installation
------------

All dependencies are available on PyPI, so ``qm_atlas`` can be installed directly
from GitHub. `uv <https://docs.astral.sh/uv/>`_ is the recommended installer:

.. code-block:: bash

   git clone https://github.com/Novartis/qm-atlas.git
   cd qm-atlas
   uv sync

To install into an existing environment with ``pip``:

.. code-block:: bash

   pip install "qm_atlas @ git+https://github.com/Novartis/qm-atlas.git"

The documentation dependencies are available through the ``docs`` extra:

.. code-block:: bash

   uv sync --extra docs        # with uv
   pip install -e ".[docs]"    # with pip (editable clone)

.. note::

   ``qm_atlas`` orchestrates external quantum-chemistry and cheminformatics
   programs (xTB, Turbomole, COSMOtherm, Jaguar, and various conformer
   generators). Before running real calculations you must tell ``qm_atlas``
   which of these programs are available and how to invoke them. See
   :doc:`software_config`.

Usage
-----

``qm_atlas`` can be used both from the command line and as a Python library:

* :doc:`cli` — the command-line interface, including the ``pipeline`` command
  and ready-to-run example workflows.
* :doc:`api/index` — the Python API reference (curated highlights plus the full
  module reference).
* :doc:`results_directory` — the results tree, file formats, and collection.

Development environment and linting
-----------------------------------

Install the declared development extra rather than individual lint tools:

.. code-block:: bash

   uv sync --extra dev
   # Keep documentation dependencies too when working on the docs:
   uv sync --extra dev --extra docs

The repository's ``.pylintrc`` loads ``pylint_pydantic`` from that environment.
It handles Pydantic's dynamically initialized fields, avoiding false
``FieldInfo has no 'source' member`` reports. Do not disable ``no-member``
globally to hide these reports.

In the VS Code Pylint extension, use the project environment and explicit
configuration, particularly in multi-root workspaces. Put the following in
this repository's folder settings (``.vscode/settings.json``, ignored by Git):

.. code-block:: json

   {
       "pylint.interpreter": ["${workspaceFolder}/.venv/bin/python"],
       "pylint.importStrategy": "fromEnvironment",
       "pylint.args": ["--rcfile=${workspaceFolder}/.pylintrc"]
   }

Run **Pylint: Restart Server** after changing the settings. The corresponding
terminal check is:

.. code-block:: bash

   .venv/bin/python -m pylint --rcfile=.pylintrc \
       --disable=all --enable=no-member \
       src/qm_atlas/command_line/pages/aggregate_conformer_properties.py

Results, summaries, and collection
----------------------------------

Run post-processing in this order: calculations and
``aggregate_conformer_properties`` -> ``summarize`` -> ``collect``.

* State and reference properties are stored per compound in
  ``{compound}_properties.csv`` with exactly the columns
  ``State_Name,Reference_ID,Property_Name,Property_Value``. An empty
  ``Reference_ID`` marks a state-wide value; unavailable values are written as
  ``NaN``. Property names (including aggregate output names) must not contain
  ``.``; state and reference identifiers must contain neither ``.`` nor ``|``.
* ``aggregate_conformer_properties`` with ``group_by: reference`` (requires
  ``selection.source: reference_results``) filters and aggregates the
  constrained results of every registered reference separately, e.g. one strain
  value per reference conformation against the shared ensemble baseline.
  References without usable results receive ``NaN``. Representative structures
  are then written per reference as ``<Reference_ID><output_suffix>.sdf``; a
  rerun replaces its own file, while a file of another state or reference is
  never overwritten.
  Unavailable aggregates are refreshed as ``NaN`` on the representative. If no
  geometry is selected, only that group's owned stale representative is removed.
* ``summarize`` rebuilds ``<compound>_summary.csv`` (selected properties in
  the four-column form) and ``<compound>_summary_wide.csv`` (one row of scalar
  cells: ``state_<role>_<property>`` with ``state_<role>.states``,
  ``state_<role>_reference_<k>_<property>`` with ``.ids``, charge-group columns
  such as ``ensemble_cosmo_logp`` with ``.states``, and finite pKas ranked per
  method) in each compound directory; see :doc:`results_directory`. By default all states, stored properties,
  references, and pKa methods are included; supplied filters combine with AND.
  Requested properties without a value become ``NaN``; unregistered reference
  IDs are skipped with a warning; pKa selection ignores the state filter. If
  nothing remains for the wide summary, a previous one is removed.
* ``collect`` concatenates saved summaries and conformer property tables, prepending
  only ``Name`` (no SMILES). Different local columns are combined with empty
  absent fields, while explicit ``NaN`` values are preserved. Existing combined
  outputs are replaced, or removed when their source tables no longer exist.
  State/reference properties are exported through the summaries; no redundant
  combined state-property table is generated. Per-compound source tables remain
  available.

The property and pKa pipeline examples end in ``summarize`` then ``collect``
without summary filters, so all stored state/reference properties and all pKa
methods are included. Their ``charge_groups.properties`` reports the grouped
charge-0 logP in the ``ensemble_cosmo_logp`` column for every compound.
Conformer-only values require an explicitly configured aggregation to appear in
the summaries; otherwise they remain in their conformer table and SDFs.

.. code-block:: yaml

   - command: summarize
     summary_options:
       states:
         charges: [0]
       properties:
         names: [cosmo_logp, ensemble_cosmo_logp, relative_energy_min]
       references:
         ids: [mol_ref_0]
       charge_groups:
         properties: [ensemble_cosmo_logp]
       pka:
         methods: [cosmo]
   - command: collect

Input tracing
-------------

* ``read_input`` merges records with identical isomeric SMILES only within the
  same SDF file. They become conformations of one state, named after the first
  such record. Separate input files are never merged with each other.
  CSV names and parent labels are read as text (e.g. ``007``, ``NA``); rows
  without parsable SMILES are recorded as ``unreadable``.
* Every import appends to ``input_table.csv`` at the results-directory root.
  ``read_input`` creates the table if it is missing, and later ``read_input`` and
  ``add_reference_conformers`` runs append to it. Rows are never deduplicated.
  Columns: ``Input_Kind`` (``state`` or ``reference``), ``Source_File``,
  ``Source_Record`` (one-based SDF record or CSV data row), ``Original_Name``,
  ``Normalized_Name``, ``Compound_Directory``, ``State_Name``, ``Reference_ID``,
  ``Status`` and ``Error``.
* Each original record gets its own row, including merged records: their names
  stay in ``Original_Name`` and ``Normalized_Name``, while ``State_Name`` shows
  the state they joined. Rejected or unreadable occurrences retain diagnostics
  and leave unmapped destination fields empty.
* Repeating a state name within or across imports with identical chemistry reuses the existing state
  and leaves its input and results unchanged. Different chemistry under a
  registered name is recorded as ``conflict`` and stops ``read_input`` with an
  error after the other inputs are registered. The existing state is unchanged.
* ``add_reference_conformers`` registers every record, including each one in a
  merged SDF group, as a new reference even when geometrically identical to an
  existing reference. Each original record is validated on its own geometry.
  ``Reference_ID`` is the reference file stem, e.g.
  ``mol_ref_0``. Several chemical matches are disambiguated by a unique exact
  normalized compound/state name; otherwise the occurrence is logged and
  recorded as ``unmapped``.
* ``collect`` copies ``input_table.csv`` into the collected output. Flat
  state-result filenames must not collide across compounds; collection rejects
  collisions before writing rather than overwriting another compound's results.
