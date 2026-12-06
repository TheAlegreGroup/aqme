=====
Tests
=====

.. include:: ../README.rst
   :start-after: tests-start
   :end-before: tests-end

Run without changing the checkout
--------------------------------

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

For short feedback while editing code, select the fast regression tier:

.. code-block:: shell

   python scripts/run_tests.py --tier fast -q
   python scripts/run_tests.py --tier integration -q

The fast tier checks calculations with small fixtures and controlled backends.
It excludes model downloads and native geometry optimization. The default
``--tier all`` runs both tiers, and CircleCI continues to run the complete suite.
Existing scientific test assertions are not changed by tier selection.

Check that regressions detect faults
-----------------------------------

CircleCI collects branch coverage and runs a short mutation smoke check before
the complete test suite. The check first verifies that selected new regressions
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
-------------------------------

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
