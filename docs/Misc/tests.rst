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
