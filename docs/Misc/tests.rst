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
