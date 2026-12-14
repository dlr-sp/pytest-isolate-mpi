import pytest

pytest.importorskip("_pytest.subtests", reason="subtests are only built into pytest starting with version 9.0")


def test_failed_subtests_fail_the_rank_test(pytester):
    pytester.makepyfile("""
        import pytest

        @pytest.mark.mpi(ranks=1)
        def test_subtests(subtests):
            for i in range(3):
                with subtests.test(msg="custom message", i=i):
                    assert i != 1
    """)

    result = pytester.runpytest("-v")

    # one failing subtest report plus one failed rank test report
    result.assert_outcomes(passed=0, failed=2)
    result.stdout.fnmatch_lines(
        [
            "*::test_subtests[[]ranks1-rank0] SUBFAILED*(i=1)*",
            "*::test_subtests[[]ranks1-rank0] FAILED*",
            "*contains 1 failed subtest*",
        ]
    )


def test_passing_subtests_are_reported(pytester):
    pytester.makepyfile("""
        import pytest

        @pytest.mark.mpi(ranks=2)
        def test_subtests(subtests):
            for i in range(2):
                with subtests.test(msg="custom message", i=i):
                    pass
    """)

    result = pytester.runpytest("-v")

    result.assert_outcomes(passed=2)
    result.stdout.fnmatch_lines(
        [
            "*::test_subtests[[]ranks2-rank0] SUBPASSED*(i=1)*",
            "*::test_subtests[[]ranks2-rank0] PASSED*",
            "*::test_subtests[[]ranks2-rank1] SUBPASSED*(i=1)*",
            "*::test_subtests[[]ranks2-rank1] PASSED*",
        ]
    )


def test_failed_subtests_are_attributed_to_their_rank(pytester):
    pytester.makepyfile("""
        import pytest

        @pytest.mark.mpi(ranks=2)
        def test_subtests(subtests, comm):
            for i in range(3):
                with subtests.test(msg="custom message", i=i):
                    assert not (comm.rank == 1 and i == 1)
    """)

    result = pytester.runpytest("-v")

    # one failing subtest report plus one failed rank test report
    result.assert_outcomes(passed=1, failed=2)
    result.stdout.fnmatch_lines(
        [
            "*::test_subtests[[]ranks2-rank0] PASSED*",
            "*::test_subtests[[]ranks2-rank1] SUBFAILED*(i=1)*",
            "*::test_subtests[[]ranks2-rank1] FAILED*",
        ]
    )
    # the passing rank test must not be escalated into a failed one
    assert "test_failed_subtests_are_attributed_to_their_rank[ranks2-rank0] FAILED" not in result.stdout.str()


def test_xfailed_subtest_does_not_fail_the_rank_test(pytester):
    pytester.makepyfile("""
        import pytest

        @pytest.mark.mpi(ranks=1)
        def test_subtests(subtests):
            with subtests.test(msg="custom message"):
                pytest.xfail("expected failure")
    """)

    result = pytester.runpytest("-v")

    result.assert_outcomes(passed=1, xfailed=1)
    result.stdout.fnmatch_lines(
        [
            "*::test_subtests[[]ranks1-rank0] SUBXFAIL*",
            "*::test_subtests[[]ranks1-rank0] PASSED*",
        ]
    )


def test_subtests_without_mpi_isolation(pytester):
    pytester.makepyfile("""
        import pytest

        @pytest.mark.mpi(ranks=2)
        def test_subtests(subtests):
            for i in range(3):
                with subtests.test(msg="custom message", i=i):
                    assert i != 1
    """)

    result = pytester.runpytest("-v", "--no-mpi-isolation")

    # one failing subtest report plus one failed test report
    result.assert_outcomes(passed=0, failed=2)
    result.stdout.fnmatch_lines(
        [
            "*::test_subtests[[]ranks2] SUBFAILED*(i=1)*",
            "*::test_subtests[[]ranks2] FAILED*",
        ]
    )
