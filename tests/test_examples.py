import importlib.util

import pytest

HAS_BUILTIN_SUBTESTS = importlib.util.find_spec("_pytest.subtests") is not None


def _run_example(pytester, *extra_args):
    # Use -vv so pytest does not truncate summary messages to the
    # terminal width, which would make the expected output depend on
    # the environment the tests are run in.
    return pytester.runpytest("-vv", "-rA", *extra_args)


@pytest.mark.parametrize(
    ["test", "outcomes", "lines"],
    [
        pytest.param("test_basic", {"passed": 2}, [], id="test_basic"),
        pytest.param(
            "test_fail",
            {"failed": 2},
            [r"FAILED .*test_fail\[ranks2-rank0\].*", r"FAILED .*test_fail\[ranks2-rank1\].*"],
            id="test_fail",
        ),
        pytest.param("test_xfail", {"xfailed": 2}, [], id="test_xfail"),
        pytest.param(
            "test_one_failing_rank",
            {"passed": 1, "failed": 1},
            [r"FAILED .*test_one_failing_rank\[ranks2-rank0\].*"],
            id="test_one_failing_rank",
        ),
        pytest.param("test_one_aborting_rank", {"passed": 1, "failed": 1}, [], id="test_one_aborting_rank"),
        pytest.param("test_autouse_fixtures", {"passed": 6}, [], id="test_autouse_fixtures"),
        pytest.param(
            "test_timeout",
            {"failed": 2},
            [
                r"Timeout occurred for test_timeout.py::test_timeout\[ranks2-rank0\]: exceeded run time limit of 5s\.",
                r"_+ test_timeout\[ranks2-rank1\] _+",
                r"Timeout occurred for test_timeout.py::test_timeout\[ranks2-rank1\]: exceeded run time limit of 5s\.",
            ],
            id="test_timeout",
        ),
        pytest.param(
            "test_mpi_deadlock",
            {"failed": 1, "passed": 1},
            [
                r"Timeout occurred for test_mpi_deadlock.py::test_mpi_deadlock\[ranks2-rank0\]: "
                r"exceeded run time limit of 10s\."
            ],
            id="test_mpi_deadlock",
        ),
        pytest.param("test_skip", {"skipped": 6}, [], id="test_skip"),
        pytest.param("test_mpi_tmp_path", {"passed": 2}, [], id="test_mpi_tmp_path"),
        pytest.param("test_no_mpi", {"passed": 1}, [], id="test_no_mpi"),
        pytest.param("test_session_scoped_fixtures", {"passed": 36}, [], id="test_cache"),
        pytest.param("test_omp_num_threads", {"passed": 3}, [], id="test_omp_num_threads"),
        pytest.param("test_unpicklable_session_fixture", {"passed": 4}, [], id="test_unpicklable_session_fixture"),
        pytest.param("test_tmp_path_factory_cached", {"passed": 4}, [], id="test_tmp_path_factory_cached"),
        pytest.param(
            "test_mpi_parametrization_without_fixture", {"passed": 5}, [], id="test_mpi_parametrization_without_fixture"
        ),
        pytest.param(
            "test_failing_subtests",
            {"passed": 0, "failed": 6},
            [
                r"SUBFAILED.* test_failing_subtests.py::test_mpi_failing_subtests\[ranks2-rank0\]",
                r"FAILED .*test_mpi_failing_subtests\[ranks2-rank0\] - contain.*",
                r"SUBFAILED.* test_failing_subtests.py::test_mpi_failing_subtests\[ranks2-rank1\]",
                r"FAILED .*test_mpi_failing_subtests\[ranks2-rank1\] - contain.*",
                r"SUBFAILED.* test_failing_subtests.py::test_non_mpi_failing_subtests",
                r"FAILED .*test_non_mpi_failing_subtests - contain.*",
            ],
            marks=pytest.mark.skipif(
                not HAS_BUILTIN_SUBTESTS,
                reason="the reported outcomes expect the subtests plugin built into pytest >= 9",
            ),
            id="test_failing_subtests",
        ),
    ],
)
def test_outcomes(pytester, test, outcomes, lines):
    pytester.copy_example(f"{test}.py")
    result = _run_example(pytester)
    result.assert_outcomes(**outcomes)
    if lines:
        result.stdout.re_match_lines(lines, consecutive=True)


@pytest.mark.parametrize(
    ["test", "outcomes", "lines"],
    [
        pytest.param("test_basic", {"passed": 1}, [], id="test_basic"),
        pytest.param("test_fail", {"failed": 1}, [r"FAILED .*test_fail\[ranks2\].*"], id="test_fail"),
        pytest.param("test_xfail", {"xfailed": 1}, [], id="test_xfail"),
        pytest.param(
            "test_one_failing_rank",
            {"passed": 0, "failed": 1},
            [r"FAILED .*test_one_failing_rank\[ranks2\].*"],
            id="test_one_failing_rank",
        ),
        pytest.param("test_autouse_fixtures", {"passed": 1, "failed": 2}, [], id="test_autouse_fixtures"),
        pytest.param("test_skip", {"skipped": 3}, [], id="test_skip"),
        pytest.param("test_mpi_tmp_path", {"passed": 1}, [], id="test_mpi_tmp_path"),
        pytest.param("test_no_mpi", {"passed": 1}, [], id="test_no_mpi"),
        pytest.param("test_session_scoped_fixtures", {"passed": 8, "failed": 16}, [], id="test_cache"),
        pytest.param(
            "test_mpi_parametrization_without_fixture", {"failed": 2}, [], id="test_mpi_parametrization_without_fixture"
        ),
        pytest.param(
            "test_failing_subtests",
            {"passed": 0, "failed": 4},
            [
                r"SUBFAILED.* test_failing_subtests.py::test_mpi_failing_subtests\[ranks2\]",
                r"FAILED .*test_mpi_failing_subtests\[ranks2\] - contain.*",
                r"SUBFAILED.* test_failing_subtests.py::test_non_mpi_failing_subtests",
                r"FAILED .*test_non_mpi_failing_subtests - contain.*",
            ],
            marks=pytest.mark.skipif(
                not HAS_BUILTIN_SUBTESTS,
                reason="the reported outcomes expect the subtests plugin built into pytest >= 9",
            ),
            id="test_failing_subtests",
        ),
    ],
)
def test_outcomes_no_isolation(pytester, test, outcomes, lines):
    pytester.copy_example(f"{test}.py")
    result = _run_example(pytester, "--no-mpi-isolation")
    result.assert_outcomes(**outcomes)
    if lines:
        result.stdout.re_match_lines(lines, consecutive=True)
