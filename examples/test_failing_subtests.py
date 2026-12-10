import pytest


@pytest.mark.mpi(ranks=2)
def test_mpi_failing_subtests(subtests):
    """A test with failing subtests, run isolated in MPI subprocesses.

    The reports of the subtests are collected in the MPI subprocesses and
    reported in the main pytest session for each rank test, just like for a
    test that is run without MPI isolation (GitHub issue #53). Since the test
    contains a failed subtest, each rank test is reported as failed itself.

    Requires pytest >= 9.0 (or the pytest-subtests plugin) for the
    ``subtests`` fixture.
    """
    for i in range(3):
        with subtests.test(msg="custom message", i=i):
            assert i != 1


def test_non_mpi_failing_subtests(subtests):
    """Same test without the ``mpi`` marker, reported identically.

    The subtest with ``i == 1`` fails and, since the test contains a failed
    subtest, the enclosing test is reported as failed as well.
    """
    for i in range(3):
        with subtests.test(msg="custom message", i=i):
            assert i != 1
