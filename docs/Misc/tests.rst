=====
Tests
=====

.. include:: ../README.rst
   :start-after: tests-start
   :end-before: tests-end

Run without changing the checkout
---------------------------------

From the repository root, use the test launcher to run tests in a disposable
copy of AQME and its fixtures:

.. code-block:: shell

   python scripts/run_tests.py -q
   python scripts/run_tests.py tests/test_qprep.py -q
   python scripts/run_tests.py --cov=aqme -q

The launcher prints the directory containing the JUnit report and, when
requested, the coverage report. These artifacts and AQME execution outputs stay
outside the source checkout. ``--artifacts PATH`` selects an artifact directory.
CircleCI uses the same launcher. Absolute paths in legacy YAML fixtures are
adapted only in the temporary copy so the fixtures work on Windows and Linux.

Failed runs retain newly created or changed calculation logs and inputs in
``failure-logs`` inside the artifact directory. Large files retain their last
2 MiB. The launcher separates JUnit XML into ``test-results`` for CircleCI;
coverage XML is an artifact, not a JUnit report. Native CREST failures also print
the exit status and the last lines of the program output in the AQME log.

For short feedback while editing code, select the fast regression tier:

.. code-block:: shell

   python scripts/run_tests.py --tier fast -q
   python scripts/run_tests.py --tier integration -q

The fast tier checks calculations with small fixtures and controlled backends.
It excludes model downloads and native geometry optimization. The default
``--tier all`` runs both tiers, and CircleCI continues to run the complete suite.
Existing scientific test assertions are not changed by tier selection.

Three CI bins
-------------

CircleCI runs three containers simultaneously. Bins 0 and 1 share the cases in
``tests/test_csearch.py``, balanced with reference timings from pipeline 970.
Bin 2 runs every other test, keeping the existing module and case order.
Tests run sequentially within each container, in a private temporary workspace.
The mutation smoke check runs once, in bin 2.

Atom identity regressions cover CSEARCH, CMIN, QDESCP, QPREP and QCORR, including
numbered hydrogens such as ``C(O[H:1])(C)``. Native checks verify the installed
RacerTS convention, FAMEX/ASE frozen positions, xTB descriptor indices and CREST
map preservation. See :doc:`../Quickstart/atom_numbering` for the conventions.
The mutation smoke check deliberately shifts atom/conformer indices, drops H
maps, truncates large SDF labels and changes backend dictionary ordering. Each
fault must produce assertion failures, rather than a collection/setup error.
It also verifies that atom renumbering cannot silently drop a conformer's
charge, multiplicity, energy or name.

Electronic-state tests also cover mapped/unmapped CSV, SDF and XYZ inputs,
independent API/CLI overrides, zero charge, singlet multiplicity, backend spin
conventions and QPREP/QCORR restarts. Native xTB tests verify that atomic
charges sum to the requested molecular charge. Failed-molecule tests check
continuation after missing conformers, missing descriptors, invalid energies
and backend exceptions, in sequential and parallel runs.

The final coverage job combines branch measurements from all three bins.
Its ``coverage.xml`` artifact reports statement and branch coverage for the
entire suite, rather than a single bin. The Coverage.py combined percentage is
``(lines-covered + branches-covered) / (lines-valid + branches-valid) * 100``.

The assignment is calculated from pytest's collected test IDs, so new tests are
included automatically. New CSEARCH cases use a small default timing estimate;
update ``CSEARCH_TIMINGS`` in ``scripts/ci_bins.py`` when new slow cases or
protocol changes materially alter the balance. Existing scientific assertions
are unchanged by the split.

To reproduce a bin locally, select its zero-based index:

.. code-block:: shell

   python scripts/run_tests.py --ci-bin 0 -q --cov=aqme --cov-branch
   python scripts/run_tests.py --ci-bin 1 -q --cov=aqme --cov-branch
   python scripts/run_tests.py --ci-bin 2 -q --cov=aqme --cov-branch

Every bin writes ``ci-plan.json`` with its selected IDs and a digest of the
complete collection. An empty bin fails. The coverage job requires all three
plans and branch measurement files, checks that their IDs cover the same suite
exactly once, and combines them before generating one Codecov report. Per-bin
JUnit reports and failure diagnostics remain separate artifacts. No CircleCI
timing-history service is required for the initial split.

Check that regressions detect faults
------------------------------------

CircleCI collects branch coverage in every bin and runs a short mutation smoke
check once, before bin 2's tests. The check first verifies that selected new regressions
pass, then introduces representative shared-default and unsorted-energy bugs
into disposable source copies. It succeeds only if the regressions detect both
faults as test failures, without collection or fixture errors.

.. code-block:: shell

   python scripts/mutation_smoke.py --artifacts /tmp/aqme-mutation-results

The original source files and test assertions are never modified. The artifacts
include each run's JUnit report and output, plus a small JSON result summary.

Profile a workflow
------------------

Use the profiling wrapper with the same options as a normal AQME command:

.. code-block:: shell

   python scripts/profile_aqme.py --report /tmp/aqme-profile.json -- --csearch --smi CCCCC --name pentane --destination /tmp/pentane

Choose paths outside the checkout for execution outputs and reports. The JSON
contains total elapsed time and per-function cumulative and exclusive times.
Profile representative inputs before choosing worker counts or changing
filtering thresholds; faster filtering can have little effect when quantum
chemical calculations dominate the total time.

Reproducibility
---------------

TBLITE refinement is checked in CI before installing FAMEX or ML dependencies.
``tests/test_tblite_independent.py`` exercises native CMIN, QDESCP, frequencies,
transition-state refinement, CLI calls and process workers while forbidding
FAMEX imports. It also runs the shipped ``aminoalcohols.csv`` example, including
racemic and stereo-defined molecules, through the default QDESCP CLI. Every
row and retained conformer must produce descriptors. Stereochemistry is checked
from the actual coordinates through CSEARCH, CMIN and the QDESCP XYZ outputs.
Stereo alignment tests allow both realized enantiomers when input SMILES leave
a center unspecified, while preserving declared stereo,
atom maps, isotopes and connectivity. CI mutation probes check both sides of
this distinction and validate that their source patterns remain applicable.
Its methane regression starts from real CSEARCH SDFs with the
same coordinates and verifies distinct C-H bond lengths for the neutral
singlet, dication singlet and neutral triplet. Both CMIN and QDESCP are checked
against independent ASE/TBLITE optimizations, using SDF states, user overrides,
and separate charge-only and multiplicity-only overrides, with mapped and
unmapped atoms. ``tests/test_tblite_parity.py`` compares the direct backend with
FAMEX 0.6.0 using the same inputs and options: neutral, cationic, anionic and
radical molecules, stored states and explicit charge/multiplicity overrides,
mapped and reordered atoms, frozen atoms and internal constraints. Coordinates
are compared atom by atom without alignment (absolute tolerance 0.0005 Angstrom),
energies within 0.00002 eV, and TS frequencies within 0.5 cm\ :sup:`-1` plus
0.05% relative tolerance for the reference's numerical Hessian noise. The TS
coordinate comparison uses ``opt_fmax=0.005`` to resolve shallow modes.
Nonstandard spin states are checked against both direct ASE/TBLITE and FAMEX
0.6.0 with the requested multiplicity, including optimized geometries and
fixed-geometry energies. FAMEX 0.5.0 silently omitted that calculator parameter;
the current reference must agree with the spin-aware results rather than
reproduce the old omission.
``AQME_REQUIRE_TBLITE_PARITY=1`` makes a missing parity reference fail CI.

The native calculator sets charge and multiplicity explicitly; it does not
use FAMEX 0.5.0's TBLITE parameter wrapper. Its L-BFGS minima protocol and
restricted-step P-RFO transition-state steps are checked against FAMEX 0.6.0.
The historical attribution in ``aqme/_prfo.py`` records the source of the
algorithm, not a dependency on the old wrapper.

Rigid-body projection has an additional independent regression. Linear
molecules must have five rigid-body modes regardless of their orientation.
``tests/test_tblite_backend.py`` verifies that projection retains the bond
stretch; ``tests/test_tblite_independent.py`` checks rotated H2 frequencies
against ASE's separate finite-difference vibration calculation. This avoids
relying on the same rank-deficient QR projection present in FAMEX 0.6.0.

``tests/test_cmin_mace_states.py`` checks CMIN with the real MACE-OMOL-0 model
through FAMEX 0.6.0. Neutral singlet, dication singlet and neutral triplet
methane start from identical coordinates. Saved geometries and energies must
match independent ASE/MACE optimizations, and changing charge alone or
multiplicity alone must change C-H bond lengths. The tests cover inherited
SDF states, combined and separate option overrides (including charge 0 and
multiplicity 1), mapped hydrogens, and both filtered and all-conformer SDFs.
The coordinate tolerance of 0.00006 Angstrom accommodates SDF rounding;
the energy tolerance is 0.000001 eV. ``AQME_REQUIRE_MACE_STATE=1`` makes missing
MACE/FAMEX dependencies fail CI. Existing mocked state-handoff tests remain
useful for filtering, clustering, parallel work and frequency-call coverage.

``tests/test_qdescp_geometry_handoff.py`` captures actual MORFEUS xTB execution
calls while running real CSEARCH, TBLITE refinement and descriptor calculations.
It compares every coordinate and atom row against the saved CMIN geometry with
``geom_opt=True`` or the unchanged CSEARCH geometry with ``geom_opt=False``.
The checks cover two conformers, mapped hydrogens, reordered atoms, frozen
positions and distance/angle/dihedral constraints, including combined constraints.
PTB, GFN2, solvated and triplet calls must all consume the same authoritative
geometry. Per-conformer descriptor SDF maps and JSON atomic values are checked
against that row order. These tests run in CI before FAMEX is installed.

Automatic atom-target regressions verify that unique heavy atoms such as
hydroxyl O, amine N and thiol S survive discovery, validation and descriptor
extraction. When an element occurs more than once, functional-group targets
identify the appropriate heavy atom. Named groups use consistent SMARTS across
these stages, automatic element targets include aromatic atoms, and explicit
user SMARTS keep their original meaning. The aminoalcohol CLI test also requires
finite O and N atomic descriptors in all CSV levels and conformer JSON files.

The release version is maintained in ``aqme/_version.py``. Packaging, log
headers, citations, documentation, and ``aqme.__version__`` read that value.
Interfaces can import ``aqme.__version__`` without loading chemistry backends.

AQME logs the Python and installed chemistry package versions, requested seed
and filtering settings, and relevant thread environment variables. Keep these
with the input structures and environment specification when comparing runs.
QDESCP descriptor workers each use one native calculation thread. CMIN retains
input order for equal-energy results even when workers finish out of order,
and automatic atomic target columns have a deterministic order.

Reproducible ordering does not guarantee bitwise agreement across different
RDKit, optimizer, model, compiler, hardware, or BLAS versions. Validate chemistry
and energy tolerances as well as conformer counts when changing methodology.

Parallel work and measured costs
--------------------------------

QDESCP uses one pool bounded by ``nprocs`` across individual conformers, including
conformers from a single SDF. Preserved geometry records are written in input
order before descriptor readers start. AQME worker messages are buffered and
printed in molecule order after the workers finish; progress indicators and
third-party output are separate from those AQME messages.

CSEARCH and CMIN can parallelize independent RMS matrix blocks. Each process
loads the prepared molecules once, and blocks transport conformer-pair indices.
Single-CPU calls and existing worker threads keep these comparisons local to
avoid nested pools. Spawn and forkserver use a higher workload threshold and
check that the calling script can safely start child processes.

Greedy conformer acceptance depends on previously accepted structures, and
QCORR duplicate references depend on earlier accepted calculations. These
decisions and file movements remain ordered. QCORR's metadata table is assembled
in one allocation. Threaded metadata reads did not improve the local 300-file
benchmark, so this stage does not create an additional pool.

Illustrative measurements on Windows with Python 3.14.10 (6 December 2026):

.. list-table:: Local measurements; timings depend on workload and hardware
   :header-rows: 1

   * - Work
     - Comparison
     - Seconds
   * - Average 25 conformers, 80 properties
     - Repeated JSON reads / reused records
     - 0.231 / 0.0042
   * - 780 heavy-atom RMS pairs
     - Repeated hydrogen removal / prepared molecules
     - 0.055 / 0.015
   * - QCORR metadata for 300 files
     - Repeated DataFrame appends / records construction
     - 0.221 / 0.033
   * - Native descriptors for six methane conformers, fixed geometries
     - One worker / three workers
     - 3.10 / 1.23
   * - 210,925 RMS pairs
     - One worker / two workers
     - 4.19 / 3.64

The native descriptor comparison retained identical HOMO values. Tests also
compare energies, orbital values, IP and SASA across worker counts. These stage
measurements do not imply the same acceleration for geometry optimization or
an entire AQME workflow; use the profiling wrapper with representative inputs.

Reviewing protocol changes in CI
--------------------------------

Check native calculation errors separately from numerical expectations. A
changed conformer count can result from a chemistry-library update, a corrected
energy window, or a filtering change. Keep geometry, charge, multiplicity,
energy ordering, energy-window and clustering assertions when updating a
deterministic count for the pinned environment. An absent output or an
unconverged optimization needs investigation rather than a relaxed count.

The review of CircleCI pipeline 970 (revision ``a23b4ba1``, 6 December 2026)
found 539 passing tests and ten failures. All real FAMEX tests passed, including
MACE, AIMNet2, xTB/tblite and the transition-state frequency calculation. CI pins
the FAMEX and MACE versions used by that run to avoid silent protocol changes.

.. list-table:: Findings from pipeline 970
   :header-rows: 1

   * - Failure group
     - Finding and action
   * - Three RDKit conformer counts
     - With the same AQME code, seeds, Python 3.14.10 and NumPy 2.5.5, RDKit
       2025.09.1 gave 30, 9 and 5; the pinned 2026.09.3 gave 28, 11 and 4.
       Updated exact expectations and retained chemistry/energy checks.
       Changing the energy window to 50 did not change these current counts.
   * - Frozen-atom filtering mock
     - Added the explicit CSEARCH energy window to the mock and checked that
       it reaches the filtering function.
   * - Rotatable bonds in butane/pentane
     - The same explicit-hydrogen molecules give three/four with RDKit
       2025.09.1 and one/two internal rotors with 2026.09.3; updated expectations.
   * - Existing CSEARCH output folder
     - Assert that earlier files survive and that the current run uses a fresh
       folder containing only its own results.
   * - Propane XYZ fixture
     - Replaced the invalid hydrogen placement with seeded RDKit geometry;
       native tblite converged in two BFGS steps in a local check. The strict
       FAMEX convergence requirement remains in force.
   * - Three CREST NCI calculations
     - Retained logs from pipeline 972 identified an extra increment of
       automatically generated constraint atom indices. Native xTB replay
       reproduced the distorted CI input within 0.00027 Angstrom and its
       out-of-range atom warning. Keeping all internal indices zero-based
       preserves methane/water connectivity through both optimization stages.

CREST recovery uses the OpenMP-compatible ``4G`` stack-size value for the retry
process, leaving the parent's stack-size setting intact. A failed sampling run
returns a failure status to CSEARCH. Unconstrained NCI recovery keeps CREST's
topology checks enabled.

The review also corrected the CMIN integration test to read the filtered SDF
and ``All_confs`` separately and check that selected energies belong to the
optimized ensemble. The empty-conformer regression now expects failed rows to
be excluded from the final QDESCP CSV, matching the documented workflow.
