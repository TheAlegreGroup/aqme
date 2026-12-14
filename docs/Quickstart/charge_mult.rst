Charge and multiplicity
=======================

AQME resolves charge and spin multiplicity independently in this order:

1. Explicit ``charge`` / ``mult`` options, including ``--charge 0`` and ``--mult 1``.
2. The current CSV row, SDF record (``Real charge`` / ``Mult``), XYZ comment,
   or parsed QM output.
3. Molecular formal charge and radical-electron count when a molecular graph
   is available; otherwise charge 0 and multiplicity 1.

For example, ``--charge 0`` overrides a CSV/SDF charge of 2 but retains its
specified multiplicity. ``--mult 1`` overrides multiplicity without changing
the inherited charge. Atom mapping does not affect electronic-state selection.
Integral strings such as ``2.0`` are accepted; fractional charges or
multiplicities, non-finite values and multiplicities below 1 are rejected.

.. code-block:: shell

   python -m aqme --qdescp --input molecules.csv --charge 0 --mult 1
   python -m aqme --qprep --files "CMIN/*.sdf" --program gaussian --qm_input "HF STO-3G"

CSEARCH writes the effective state to its SDF outputs. CMIN resolves each SDF
record separately and preserves that state in all conformers, filtering,
clustering and frequency calculations. Energies from different electronic
states are not compared when filtering or clustering. QPREP inherits the
saved state unless explicitly overridden. QCORR restart generation similarly
retains parsed charge/multiplicity or applies explicit overrides.

XYZ files can specify ``charge=2 mult=3``, ``charge = 2 mult = 3``, or a plain
``2 3`` comment. Each frame uses its own comment. QDESCP saves the effective
state in XYZ comments, descriptor JSON, Boltzmann JSON and preserved CMIN SDFs.
Existing CSV charge/multiplicity columns reflect explicit overrides in the
descriptor outputs; the original input CSV remains unchanged.

Multiplicity and backend conventions
------------------------------------

``mult`` always means spin multiplicity, :math:`2S+1`, within AQME. FAMEX's
``spin`` field also takes multiplicity. MORFEUS/xTB interfaces that expect an
unpaired-electron count receive ``mult - 1`` at that boundary. The singlet-triplet
gap descriptor intentionally performs an additional triplet calculation for
singlet inputs; it does not change the molecule's saved electronic state.

For CMIN with ``program='mace'``, FAMEX 0.6.0 passes the effective charge and
multiplicity to MACE-OMOL-0 through ASE's ``charge`` and ``spin`` metadata.
Changing either value can change the optimized geometry and energy, even from
identical starting coordinates. The size of the change depends on the molecule
and electronic states; distinct states need not have distinct geometries.
``tests/test_cmin_mace_states.py`` verifies the real CMIN results against direct
MACE-OMOL-0 optimizations, including inherited SDF states and user overrides.

QDESCP keeps separate files with identical SMILES but different electronic
states. Boltzmann averaging requires one electronic state per molecule; a
mixed-state ensemble is reported and omitted rather than averaged across
incomparable energies. Other input molecules continue normally.

Failed molecules
----------------

If one molecule produces no valid conformers or descriptors, QDESCP logs the
failure and continues calculating the remaining molecules. Failed rows are
excluded from the descriptor CSVs. A missing result is not filled from another
row with the same SMILES. This behavior applies to sequential and parallel
descriptor execution, with or without the initial CMIN optimization.
