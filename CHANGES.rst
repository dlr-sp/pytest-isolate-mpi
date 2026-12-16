Changelog
=========

Version 0.5.1
-------------

- Fixed an ``INTERNALERROR`` when an MPI test is parametrized with
  unhashable values, e.g. lists. The plugin now identifies the rank
  tests of one MPI run by their node IDs instead of their parameter
  values. (`#61`_)

.. _#61: https://github.com/dlr-sp/pytest-isolate-mpi/issues/61

Version 0.5
-------------

- Fixed the percentage and test count tracking of ``pytest`` for MPI
  tests. Previously, an MPI test was collected as a single test, while
  one test report per MPI process was produced, which made ``pytest``
  report completion percentages beyond 100% and more results than
  collected tests. Now, MPI tests are parametrized over the new autouse
  fixture ``mpi_rank``, so each MPI process of a test run gets its own
  collected test and report. The reports of all rank tests of one test
  run are gathered from a single MPI job. Note that this changes the
  node IDs of MPI test reports, e.g., from ``test_mpi[2][rank=0]`` to
  ``test_mpi[2-rank0]``. (`#25`_)

- Fixed reporting of tests that use subtests: the reports of the subtests of
  an MPI test are now collected in the MPI subprocesses and reported in the
  main ``pytest`` session for each rank test. A rank test that contains
  failed subtests is reported as failed itself, as pytest does for tests
  without MPI isolation (pytest >= 9.0). (`#53`_)

- Fixed dispatching of MPI test subsessions when ``pytest`` is run with
  ``-q``. (`#54`_)

- The node IDs of MPI tests now use a ``ranks<N>`` prefix to make the
  number of MPI processes self-explanatory, e.g. from ``test_mpi[2-rank0]``
  to ``test_mpi[ranks2-rank0]``. (`#57`_)

- Fixed terminal output formatting when ``pytest`` is run with ``-s``.
  MPI subsession headers now start on a new line and redundant test result
  output from individual MPI ranks is surpressed. (`#59`_)

.. _#25: https://github.com/dlr-sp/pytest-isolate-mpi/issues/25
.. _#53: https://github.com/dlr-sp/pytest-isolate-mpi/issues/53
.. _#54: https://github.com/dlr-sp/pytest-isolate-mpi/issues/54
.. _#57: https://github.com/dlr-sp/pytest-isolate-mpi/issues/57
.. _#59: https://github.com/dlr-sp/pytest-isolate-mpi/issues/59

Version 0.4.1
-------------

- Fixed ``previous item was not torn down properly`` errors after a
  module that contains a non-MPI test and ends with an MPI test. The
  module is now torn down after its last MPI test, as it is after a
  non-MPI test. (`#48`_)

.. _#48: https://github.com/dlr-sp/pytest-isolate-mpi/issues/48

Version 0.4
-----------

- The ``mpi_ranks`` test argument is now optional. A new autouse
  ``mpi_ranks`` fixture provides the number of MPI processes for each
  test, so MPI tests no longer need to declare this argument when they
  do not use it. (`#43`_)

- Fixed running non-MPI tests inside an existing MPI environment when
  ``pytest-isolate-mpi`` is loaded. The nested MPI environment check is
  now only performed when MPI isolation is actually used. (`#42`_)

- Fixed VS Code test execution for MPI tests by preventing
  ``vscode_pytest`` from being forwarded to MPI subprocesses and by
  keeping report node IDs stable across MPI ranks. (`#39`_)

- Fixed compatibility with ``pytest-forked`` so that non-MPI tests can
  still be executed with ``--forked`` when ``pytest-isolate-mpi`` is
  installed. (`#38`_)

- Compatibility with Pytest >= 9.1 has been restored. Pytest's
  ``tmp_path_factory``, which is no longer picklable since Pytest 9.1, is
  serialized with a dedicated recipe so it remains cached and all
  subsessions keep sharing one base temporary directory. Session-scoped
  fixtures whose result still cannot be pickled are skipped by the fixture
  cache and re-evaluated in each subsession, instead of crashing the run.
  The cache file is only created once the fixture result has been
  serialized successfully, so a failed write can no longer leave a
  truncated file behind that would make subsequent subsessions fail with
  ``EOFError``. (`#36`_)

- Python 3.10 or newer and Pytest 7.3 or newer are now required, matching
  the versions covered by the CI test matrix.

- The ``mpi`` marker now accepts an optional ``threads`` argument.
  When set, ``OMP_NUM_THREADS`` is configured for each isolated MPI process.
  (`#37`_)

- Two command line options for the use of independent Python executables
  and Pytest configurations in the main session and subsessions have
  been added. This enhances the ability for use with e.g. Apptainer,
  allowing a main session outside of a container to spawn containerized
  subsessions. (`#33`_)

.. _#33:  https://github.com/dlr-sp/pytest-isolate-mpi/pull/33
.. _#36:  https://github.com/dlr-sp/pytest-isolate-mpi/pull/36
.. _#37:  https://github.com/dlr-sp/pytest-isolate-mpi/pull/37
.. _#38:  https://github.com/dlr-sp/pytest-isolate-mpi/pull/38
.. _#39:  https://github.com/dlr-sp/pytest-isolate-mpi/pull/39
.. _#42:  https://github.com/dlr-sp/pytest-isolate-mpi/pull/42
.. _#43:  https://github.com/dlr-sp/pytest-isolate-mpi/pull/43

Version 0.3
-----------

- A command line option to disable MPI and/or process isolation has been
  added. This is particularly useful for debugging MPI-parallel test
  cases. (`#24`_)

- Command line options to set a default test timeout and test timeout
  unit for all MPI-parallel tests have been added. (`#20`_)

.. _#20: https://github.com/dlr-sp/pytest-isolate-mpi/issues/20
.. _#24: https://github.com/dlr-sp/pytest-isolate-mpi/issues/24

Version 0.2
-----------

- An option to customize the command used to launch Pytest in MPI has
  been added. This enables test runs on HPC environments in which
  individual tests are scheduled as jobs via the HPC batch system.
  (`#10`_)

- An unhandled edge case when using a session-scoped fixture in
  non-parametrized tests was fixed. (`#14`_)

- Session-scoped fixtures are now only cached within the MPI-parallel
  Pytest sub sessions. This allows the use of session-scoped fixtures
  which cannot be pickled for non-MPI tests.

- Most of Pytest's CLI options are now passed the MPI-parallel
  sub sessions. (`#10`_)

.. _#10:  https://github.com/dlr-sp/pytest-isolate-mpi/issues/10
.. _#11:  https://github.com/dlr-sp/pytest-isolate-mpi/issues/11
.. _#14:  https://github.com/dlr-sp/pytest-isolate-mpi/pull/14

Version 0.1
-----------

- Initial release.

