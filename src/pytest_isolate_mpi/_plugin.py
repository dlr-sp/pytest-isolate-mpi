"""
Support for testing python code with MPI and pytest
"""

from __future__ import annotations

import dataclasses
import subprocess
import pickle
import shutil
from tempfile import TemporaryDirectory

import collections
import os
import pytest


from _pytest import runner
from _pytest.main import Session
from _pytest.reports import TestReport

from ._constants import ENVIRONMENT_VARIABLE_TO_HIDE_INNARDS_OF_PLUGIN
from ._constants import MPIMarkerEnum
from ._constants import MPI_DEFAULT_TEST_TIMEOUT_ARG
from ._constants import MPI_DEFAULT_TEST_TIMEOUT_UNIT_ARG
from ._constants import MPI_ENV_HINTS
from ._constants import NO_MPI_ISOLATION_ARG
from ._constants import TIME_UNIT_CONVERSION
from ._constants import VERBOSE_MPI_ARG
from ._constants import OMP_NUM_THREADS_ENV
from ._fixturecache import _load_fixture_result
from ._fixturecache import _cache_fixture_result
from .fixtures import comm_fixture  # pylint: disable=unused-import
from .fixtures import mpi_rank_fixture  # pylint: disable=unused-import
from .fixtures import mpi_ranks_fixture  # pylint: disable=unused-import
from .fixtures import mpi_tmpdir_fixture  # pylint: disable=unused-import
from .fixtures import mpi_tmp_path_fixture  # pylint: disable=unused-import
from ._subsession import assemble_sub_pytest_cmd


@dataclasses.dataclass(init=False)
class MPIConfiguration:
    """Configuration defining how to execute an MPI-parallel subprocess"""

    mpi_executable: str
    mpi_option_for_processes: str
    mpi_command_line_arguments: list[str]

    def __init__(
        self, mpi_executable: str = None, mpi_option_for_processes="-n", mpi_command_line_args: list[str] = None
    ):
        if not mpi_executable:
            self.mpi_executable = self.__deduce_mpirun_executable()
        else:
            if shutil.which(mpi_executable) is None:
                pytest.exit(
                    f"failed to find mpi executable {mpi_executable} as defined in ini-file.",
                    pytest.ExitCode.USAGE_ERROR,
                )
            self.mpi_executable = mpi_executable
        self.mpi_option_for_processes = mpi_option_for_processes
        self.mpi_command_line_arguments = mpi_command_line_args if mpi_command_line_args else []

    def extend_command_for_parallel_execution(self, cmd: list[str], ranks: int) -> list[str]:
        """Extend a given command sequence by the mpirun call for the given number of ranks."""
        parallel_cmd = (
            [
                self.mpi_executable,
                self.mpi_option_for_processes,
                str(ranks),
            ]
            + self.mpi_command_line_arguments
            + cmd
        )

        return parallel_cmd

    @staticmethod
    def __deduce_mpirun_executable() -> str:  # pylint: disable=inconsistent-return-statements
        if shutil.which("mpirun") is not None:
            return "mpirun"
        if shutil.which("mpiexec") is not None:
            return "mpiexec"
        pytest.exit("failed to find mpirun/mpiexec required for starting MPI tests", pytest.ExitCode.USAGE_ERROR)


@dataclasses.dataclass
class _SubsessionReports:
    """Reports of a dispatched MPI subsession, sorted by the rank of the reporting process.

    The reports of the rank tests of a group are collected here as soon as one
    of the rank tests dispatches the MPI test run; the remaining rank tests
    consume their reports from here when pytest executes them.
    """

    reports_by_rank: dict[int, list]
    failure_reason: str | None = None
    timeout_in: tuple = ("NaN", "N/A")
    sections: list = dataclasses.field(default_factory=list)
    sections_consumed: bool = False


class MPIPlugin:
    """
    pytest plugin to assist with testing MPI-using code
    """

    _is_forked_mpi_environment: bool = False
    _verbose_mpi_info: bool = False
    _no_mpi_isolation: bool = False
    _mpi_default_test_timeout: float | None = None
    _mpi_default_test_timeout_unit: str = "s"
    _mpi_configuration: MPIConfiguration
    _session: Session | None = None
    _cache_tempdir: TemporaryDirectory | None = None
    _subsession_reports: dict = {}
    _collected_reports: list | None = None

    def pytest_configure(self, config):
        """
        Hook setting config object (always called at least once)
        """
        self._is_forked_mpi_environment = bool(os.environ.get(ENVIRONMENT_VARIABLE_TO_HIDE_INNARDS_OF_PLUGIN, ""))
        self._verbose_mpi_info = config.getoption(VERBOSE_MPI_ARG)
        self._no_mpi_isolation = config.getoption(NO_MPI_ISOLATION_ARG)
        self._mpi_default_test_timeout = config.getoption(MPI_DEFAULT_TEST_TIMEOUT_ARG)
        self._mpi_default_test_timeout_unit = config.getoption(MPI_DEFAULT_TEST_TIMEOUT_UNIT_ARG)

        self._mpi_configuration = MPIConfiguration(
            mpi_executable=config.getini("mpi_executable"),
            mpi_option_for_processes=config.getini("mpi_option_for_processes"),
            mpi_command_line_args=config.getini("mpi_command_line_args"),
        )

    @pytest.hookimpl(hookwrapper=True)
    def pytest_generate_tests(self, metafunc):
        """Extend the marker @pytest.mark.mpi such that we have parametrization of the tests w.r.t. # ranks.

        The parametrization is added after all other ``pytest_generate_tests``
        implementations have contributed their parameters, so that the MPI rank
        parametrization varies fastest. Thus, all rank tests belonging to one
        MPI test run are executed directly one after the other.
        """
        yield
        self._parametrize_mpi_ranks(metafunc)

    def _parametrize_mpi_ranks(self, metafunc):
        for mark in metafunc.definition.iter_markers(name="mpi"):
            threads = mark.kwargs.get("threads")

            if threads is not None:
                if not isinstance(threads, int) or isinstance(threads, bool) or threads <= 0:
                    pytest.exit(
                        "Number of OpenMP threads must be a positive integer",
                        pytest.ExitCode.USAGE_ERROR,
                    )
            ranks = mark.kwargs.get("ranks")
            if ranks is not None:
                list_of_ranks = self._parse_mpi_marker_ranks_arg(ranks)

                for rank in list_of_ranks:
                    if not isinstance(rank, int) or rank <= 0:
                        pytest.exit("Number of MPI ranks must be a positive integer", pytest.ExitCode.USAGE_ERROR)

                if self._no_mpi_isolation:
                    if "mpi_ranks" in metafunc.fixturenames:
                        metafunc.parametrize("mpi_ranks", list_of_ranks, ids=[f"ranks{r}" for r in list_of_ranks])
                elif "mpi_ranks" in metafunc.fixturenames and "mpi_rank" in metafunc.fixturenames:
                    # The rank parametrization depends on the number of ranks, so both
                    # parameters are parametrized jointly. This way each MPI process of
                    # a test run gets its own collected test, which keeps the number of
                    # reports consistent with the number of collected tests.
                    # ``mpi_rank`` is parametrized indirectly so that the fixture
                    # function runs and can resolve the actual rank in forked MPI
                    # subsessions.
                    rank_combinations = [(ranks, rank) for ranks in list_of_ranks for rank in range(ranks)]
                    metafunc.parametrize(
                        "mpi_ranks,mpi_rank",
                        rank_combinations,
                        ids=[f"ranks{ranks}-rank{rank}" for ranks, rank in rank_combinations],
                        indirect=["mpi_rank"],
                    )
                else:
                    pytest.exit("MPI test without mpi_ranks and/or mpi_rank fixture.", pytest.ExitCode.INTERNAL_ERROR)

    @staticmethod
    def _parse_mpi_marker_ranks_arg(ranks: int | collections.abc.Sequence[int]) -> list[int]:
        if isinstance(ranks, collections.abc.Sequence):
            list_of_ranks = ranks
        elif isinstance(ranks, int):
            list_of_ranks = [ranks]
        else:
            list_of_ranks = []
            pytest.exit("Range of MPI ranks must be an integer or an integer sequence", pytest.ExitCode.USAGE_ERROR)
        return list_of_ranks

    def pytest_runtest_setup(self, item):
        """
        Hook for doing additional MPI-related checks on mpi marked tests
        """
        for mark in item.iter_markers(name="mpi"):
            if mark.args:
                raise ValueError("mpi mark does not take positional args")

    @pytest.hookimpl(trylast=True)
    def pytest_sessionstart(self, session):
        # Disable redundant terminal reporting in MPI subsessions
        # to prevent interleaved output from multiple ranks.
        # Test results are reported by the main session.
        if self._is_forked_mpi_environment and session.config.option.capture == "no":
            pluginmanager = session.config.pluginmanager
            reporter = pluginmanager.get_plugin("terminalreporter")

            if reporter is not None:
                pluginmanager.unregister(reporter)

        self._session = session
        self._subsession_reports = {}
        if "PYTEST_MPI_CACHE_PATH" not in os.environ:
            self._cache_tempdir = TemporaryDirectory()  # pylint: disable=consider-using-with
            os.environ["PYTEST_MPI_CACHE_PATH"] = self._cache_tempdir.name

    @pytest.hookimpl
    def pytest_sessionfinish(self, session):  # pylint: disable=unused-argument
        if self._cache_tempdir is not None:
            self._cache_tempdir.cleanup()
        self._session = None
        # Release any reports that were not consumed by their rank tests.
        self._subsession_reports = {}

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(self, item: pytest.Item, nextitem: pytest.Item | None):
        if self._is_forked_mpi_environment:
            # In the MPI subsessions the reports are logged directly while they
            # are produced, and are shipped to the main session from there.
            self._mpi_runtestprococol_inner(item)
            return True

        if self._no_mpi_isolation or not item.get_closest_marker("mpi"):
            return None

        reports = self._mpi_runtestprotocol(item)

        ihook = item.ihook
        ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)

        for rep in reports:
            ihook.pytest_runtest_logreport(report=rep)

        if not self._mpi_sibling_follows(item, nextitem):
            # The test ran in subprocesses; tear down here what the
            # next item does not share.
            setupstate = item.session._setupstate  # pylint: disable=protected-access
            call = pytest.CallInfo.from_call(lambda: setupstate.teardown_exact(nextitem), when="teardown")
            ihook.pytest_runtest_logreport(report=TestReport.from_item_and_call(item, call))

        ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)

        return True

    def _mpi_runtestprococol_inner(self, item):
        try:
            from mpi4py import MPI  # pylint: disable=import-outside-toplevel
        except ImportError:
            pytest.fail("MPI tests require that mpi4py be installed")

        comm = MPI.COMM_WORLD
        # Log the reports in the subsession such that every report that pytest
        # produces for the item is collected, in particular the reports of
        # subtests, which ``runtestprotocol`` does not return. Logging the
        # reports also lets pytest turn the report of a test that contains
        # failed subtests into a failed one; this happens while the reports are
        # logged and thus has to precede the pickling below (see issue #53).
        self._collected_reports = []
        try:
            runner.runtestprotocol(item, log=True)
            for report in self._collected_reports:
                setattr(report, "rank", comm.rank)
            if not os.path.isdir(os.environ["PYTEST_MPI_REPORTS_PATH"]):
                raise RuntimeError(
                    "Could not find temporary directory. If you are using SLURM running on multiple "
                    "compute nodes, this is likely because each node has its own local `/tmp`. Try setting "
                    "`$TMPDIR` to a single directory outside the compute nodes."
                )
            with open(os.path.join(os.environ["PYTEST_MPI_REPORTS_PATH"], f"{comm.rank}"), mode="wb") as f:
                pickle.dump(self._collected_reports, f)
        finally:
            # Stop collecting: reports logged later, e.g., upon the teardown of
            # a preceding test in the subsession, are not reports of this test.
            # The ``None`` value effectively disables the
            # ``pytest_runtest_logreport`` hook which is called indiscriminately
            # for each test report.
            self._collected_reports = None

    @pytest.hookimpl
    def pytest_runtest_logreport(self, report):
        # Collect the reports logged in an MPI subsession, so that they can be
        # shipped to and re-logged in the main session. Only reports that are
        # logged while the list is set, i.e., during the run-test protocol of
        # the executed test, are collected.
        if self._collected_reports is not None:
            self._collected_reports.append(report)

    def _mpi_runtestprotocol(self, item):
        # double check whether MPI environment variables are residing in the forked env
        if not self._is_forked_mpi_environment:
            for env in MPI_ENV_HINTS:
                if os.getenv(env):
                    pytest.exit("forked MPI tests cannot be run in an MPI environment", pytest.ExitCode.USAGE_ERROR)

        callspec_params = item.callspec.params if hasattr(item, "callspec") else {}
        mpi_ranks = callspec_params.get("mpi_ranks", 1)
        mpi_rank = callspec_params.get("mpi_rank", 0)

        threads = None
        timeout = None
        timeout_in = ("NaN", "N/A")
        for mark in item.iter_markers(name="mpi"):
            threads = mark.kwargs.get("threads")

            timeout = mark.kwargs.get("timeout", self._mpi_default_test_timeout)
            if timeout is not None:
                unit = mark.kwargs.get("unit", self._mpi_default_test_timeout_unit)
                timeout_in = (unit, timeout)
                timeout = TIME_UNIT_CONVERSION[unit](timeout)

        group_key = self._mpi_group_key(item)
        subsession_reports = self._subsession_reports.get(group_key)
        if subsession_reports is None:
            # The MPI job for this group of rank tests has not been dispatched yet.
            subsession_reports = self._dispatch_mpi_subsession(item, mpi_ranks, threads, timeout, timeout_in)
            self._subsession_reports[group_key] = subsession_reports
        reports = subsession_reports.reports_by_rank.pop(mpi_rank, None)

        if not reports:
            # This rank did not write a report, e.g., because the MPI job was
            # terminated upon a timeout or the rank exited prematurely.
            reports = [self._synthesized_mpi_failure(item, subsession_reports)]
        else:
            for rep in reports:
                rep.nodeid = item.nodeid
                rep.location = item.location
        return reports

    def _dispatch_mpi_subsession(self, item, mpi_ranks, threads, timeout, timeout_in):
        # pylint: disable=too-many-arguments, too-many-locals
        cmd = self._mpi_configuration.extend_command_for_parallel_execution(
            cmd=assemble_sub_pytest_cmd(self._session.config.option, item.nodeid),
            ranks=mpi_ranks,
        )

        if self._verbose_mpi_info:
            print(f"dispatching command: {cmd}")

        mpi_proc_result = None
        timeout_expired = False

        with TemporaryDirectory() as tmpdir:
            run_env = os.environ.copy()
            run_env[ENVIRONMENT_VARIABLE_TO_HIDE_INNARDS_OF_PLUGIN] = "1"
            run_env["PYTEST_MPI_REPORTS_PATH"] = tmpdir
            if threads is not None:
                run_env[OMP_NUM_THREADS_ENV] = str(threads)

            # Complete the current output line before launching an MPI
            # subsession with uncaptured output.
            if self._session.config.option.capture == "no":
                terminalreporter = self._session.config.pluginmanager.get_plugin("terminalreporter")
                if terminalreporter is not None:
                    terminalreporter.ensure_newline()

                    # In quiet mode progress indicators may leave an open
                    # line that ensure_newline() does not detect.
                    if terminalreporter._tw.width_of_current_line > 0:
                        terminalreporter.write_line("")
                    terminalreporter.flush()

            try:
                # FIXME: disable capturing if -s is passed to pytest
                mpi_proc_result = subprocess.run(
                    cmd,
                    env=run_env,
                    universal_newlines=True,
                    timeout=timeout,
                    capture_output=self._session.config.option.capture != "no",
                    check=False,
                    cwd=self._session.config.rootdir,
                )
            except subprocess.TimeoutExpired:
                timeout_expired = True

            reports_by_rank = {}
            missing_reports = False
            for i in range(mpi_ranks):
                try:
                    with open(os.path.join(tmpdir, f"{i}"), mode="rb") as f:
                        reports_by_rank[i] = pickle.load(f)
                except FileNotFoundError:
                    missing_reports = True

        failure_reason = None
        sections = []
        if missing_reports:
            failure_reason = "timeout" if timeout_expired else "premature"
            if mpi_proc_result is not None:
                if mpi_proc_result.stdout is not None:
                    sections.append(("Captured stdout", mpi_proc_result.stdout))
                if mpi_proc_result.stderr is not None:
                    sections.append(("Captured stderr", mpi_proc_result.stderr))

        return _SubsessionReports(
            reports_by_rank=reports_by_rank,
            failure_reason=failure_reason,
            timeout_in=timeout_in,
            sections=sections,
        )

    @staticmethod
    def _synthesized_mpi_failure(item, subsession_reports):
        if subsession_reports.failure_reason == "timeout":
            msg = (
                f"Timeout occurred for {item.nodeid}: exceeded run time limit of "
                f"{subsession_reports.timeout_in[1]}{subsession_reports.timeout_in[0]}."
            )
        else:
            msg = "At least one MPI process has exited prematurely."
        rep = TestReport(
            nodeid=item.nodeid, location=item.location, outcome="failed", when="call", keywords={}, longrepr=msg
        )
        if subsession_reports.sections and not subsession_reports.sections_consumed:
            rep.sections.extend(subsession_reports.sections)
            subsession_reports.sections_consumed = True
        return rep

    @staticmethod
    def _mpi_group_key(item):
        """Key identifying all rank tests of one MPI test run of a test function."""
        # The rank tests of one MPI run differ only in ``mpi_rank`` and
        # thus in the ``-rank<N>`` suffix of their node ID. Use the node
        # ID without that suffix as key: it is a hashable string that
        # uniquely identifies the parametrization, unlike the parameter
        # values, which may be unhashable (e.g. a list).
        callspec = getattr(item, "callspec", None)
        if callspec is None:
            return item.nodeid
        suffix = f"-rank{callspec.params['mpi_rank']}]"
        if item.nodeid.endswith(suffix):
            return item.nodeid[: -len(suffix)] + "]"
        return item.nodeid

    def _mpi_sibling_follows(self, item, nextitem):
        """Whether the next item is another rank test of the same MPI test run."""
        if nextitem is None or not nextitem.get_closest_marker("mpi"):
            return False
        return self._mpi_group_key(nextitem) == self._mpi_group_key(item)

    def pytest_terminal_summary(self, terminalreporter, exitstatus, config):  # pylint: disable=unused-argument
        """Hook for printing MPI info at the end of the run"""
        if self._verbose_mpi_info:
            self._report_mpi_information(terminalreporter)

    def _report_mpi_information(self, terminalreporter):
        terminalreporter.section("MPI Information")
        try:
            from mpi4py import MPI, rc, get_config  # pylint: disable=import-outside-toplevel
        except ImportError:
            terminalreporter.write("Unable to import mpi4py")
        else:
            comm = MPI.COMM_WORLD
            terminalreporter.write(f"rank: {comm.rank}\n")
            terminalreporter.write(f"size: {comm.size}\n")

            terminalreporter.write(f"MPI version: {'.'.join([str(v) for v in MPI.Get_version()])}\n")
            terminalreporter.write(f"MPI library version: {MPI.Get_library_version()}\n")

            vendor, vendor_version = MPI.get_vendor()
            terminalreporter.write(f"MPI vendor: {vendor} {'.'.join([str(v) for v in vendor_version])}\n")

            terminalreporter.write("mpi4py rc:\n")
            for name, value in vars(rc).items():
                terminalreporter.write(f" {name}: {value}\n")

            terminalreporter.write("mpi4py config:\n")
            for name, value in get_config().items():
                terminalreporter.write(f" {name}: {value}\n")

    @pytest.hookimpl
    def pytest_fixture_setup(self, fixturedef, request):
        if self._is_forked_mpi_environment:
            return _load_fixture_result(fixturedef, request)
        return None

    @pytest.hookimpl
    def pytest_fixture_post_finalizer(self, fixturedef, request):
        if self._is_forked_mpi_environment:
            _cache_fixture_result(fixturedef, request)


def pytest_configure(config):
    """
    Add pytest-isolate-mpi to pytest (see pytest docs for more info)
    """
    config.addinivalue_line("markers", f"{MPIMarkerEnum.MPI.value}: Tests that require being run with MPI/mpirun")
    config.pluginmanager.register(MPIPlugin())


def pytest_addoption(parser):
    """
    Add pytest-isolate-mpi options to pytest cli and ini file
    """
    group = parser.getgroup("mpi", description="support for MPI-enabled code")
    group.addoption(
        VERBOSE_MPI_ARG, action="store_true", default=False, help="Include detailed MPI information in output."
    )
    group.addoption(
        NO_MPI_ISOLATION_ARG, action="store_true", default=False, help="Run tests without MPI and/or process isolation."
    )
    group.addoption(
        MPI_DEFAULT_TEST_TIMEOUT_ARG,
        type=float,
        default=None,
        metavar="DURATION",
        help="Default timeout after which MPI tests should be aborted. Defaults to no timeout, if not specified.",
    )
    group.addoption(
        MPI_DEFAULT_TEST_TIMEOUT_UNIT_ARG,
        choices=list(TIME_UNIT_CONVERSION.keys()),
        default="s",
        help="Default unit for test timeouts. Defaults to seconds, if not specified.",
    )
    group.addoption(
        "--python-executable",
        default=None,
        type=str,
        help="Path to a custom Python executable used to run subsessions.",
    )
    group.addoption(
        "--custom-ini-for-subsession",
        type=str,
        default=None,
        help="Path to custom Pytest ini file to use for the subsession instead of the one used by the outer session. "
        "Note that the '--override-ini' option is still applied to both ini files.",
    )
    parser.addini(
        "mpi_executable", type="string", default=None, help="mpi executable (e.g. 'mpirun', 'mpiexec', 'srun')"
    )
    parser.addini(
        "mpi_option_for_processes", type="string", default="-n", help="mpi option for number of processes ('-n')"
    )
    parser.addini(
        "mpi_command_line_args", type="args", default=None, help="mpi command line arguments (e.g. '--bind-to core')"
    )
