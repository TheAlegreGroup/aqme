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

AQME logs the Python and installed chemistry package versions, requested seed
and filtering settings, and relevant thread environment variables. Keep these
with the input structures and environment specification when comparing runs.
QDESCP descriptor workers each use one native calculation thread. CMIN retains
input order for equal-energy results even when workers finish out of order,
and automatic atomic target columns have a deterministic order.

Reproducible ordering does not guarantee bitwise agreement across different
RDKit, optimizer, model, compiler, hardware, or BLAS versions. Validate chemistry
and energy tolerances as well as conformer counts when changing methodology.
