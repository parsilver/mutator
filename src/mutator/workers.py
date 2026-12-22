"""Run mutants in private workers, the way clj-mutate runs its own.

Each worker is a directory under target/mutation-workers. A JavaScript or
TypeScript worker is a copy of the project: Node and Vite resolve a module by
its real path, so a link would lead them back to the original tree. For every
other language, project files are linked in. An Xcode project, workspace, or
asset catalog is copied instead. xcodebuild realpaths a project symlink and
would compile the original tree. actool does not follow a symlinked catalog,
so a mutant that still compiles is reported killed. The file under test is a private copy, so workers can
mutate it at the same time without touching the original tree. The worker
is removed when the file's mutants finish.
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Lock

from mutator.model import Site
from mutator.runner import Command, CommandResult, test_count
from mutator.sites import apply_site

# Build output and the worker tree itself must not be shared. A link to
# ``target`` would point a worker at the directory that contains the worker.
SKIP_LINK = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".idea",
        ".venv",
        "venv",
        "target",
        "dist",
        "build",
        "out",
        "coverage",
        ".metrics",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".clj-kondo",
        ".gradle",
        ".build",
        ".swiftpm",
        "DerivedData",
    }
)

# Too large to copy, and nothing in them is a mutated source.
LINKED = frozenset({"node_modules", ".next", ".turbo", ".nx", ".parcel-cache"})

# Build output at the root. Below it, a package's ``dist`` or a module named
# ``build`` can be what a test imports, so a copied project keeps those.
_NESTED_SKIP = SKIP_LINK - {"dist", "build", "out", "coverage"}

# The files whose worker is a copy of the project.
_COPIED = frozenset({".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"})

# A name no project defines. A run that loads the broken copy reports it.
PROBE = "worker_probe"

# A type checker or a linter in the test command must not report the probe:
# that would say nothing about which file the tests load.
_BREAK = f"/* eslint-disable */\n// @ts-nocheck\n{PROBE};"

CONFIGS = (
    "deps.edn",
    "bb.edn",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "settings.gradle",
    "go.mod",
    "go.sum",
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "tsconfig.json",
    "Cargo.toml",
    "Cargo.lock",
    "pyproject.toml",
    "pytest.ini",
    "setup.cfg",
    "setup.py",
    "conftest.py",
    "requirements.txt",
    "Pipfile",
    "poetry.lock",
)


def worker_count(site_count: int, requested: int | None) -> int:
    """The smaller of the sites, the cores, and an explicit --max-workers."""

    processors = os.cpu_count() or 1
    limit = processors if requested is None else requested
    return min(site_count, processors, limit)


def new_run_dir(root: Path) -> Path:
    directory = root / "target" / "mutation-workers" / f"run-{uuid.uuid4()}"
    directory.mkdir(parents=True)
    return directory


def symlink(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target.resolve())


def delete_tree(path: Path, attempts: int = 20, sleep=time.sleep) -> None:
    """Remove a worker tree without following a link into the real project.

    Gradle can still be flushing a test report when the client exits, so a
    directory that looked empty can gain a file before ``rmdir``. Retry the
    walk instead of aborting the file's mutation run.
    """

    last: OSError | None = None
    for attempt in range(attempts):
        try:
            _delete_once(path)
            return
        except OSError as error:
            last = error
            if attempt + 1 < attempts:
                sleep(0.25 * (attempt + 1))
    if last is not None:
        raise last


def _delete_once(path: Path) -> None:
    if path.is_symlink():
        path.unlink(missing_ok=True)
        return
    if not path.exists():
        return
    if path.is_dir():
        for child in list(path.iterdir()):
            _delete_once(child)
        path.rmdir()
        return
    path.unlink(missing_ok=True)


def _copy_configs(worker: Path, root: Path, relative: str) -> None:
    for name in CONFIGS:
        source = root / name
        if not source.is_file():
            continue
        if name == relative:
            continue
        (worker / name).write_bytes(source.read_bytes())


def _copied_bundle(path: Path) -> bool:
    """A directory the build realpaths or will not follow as a link.

    A file that merely ends in one of these suffixes stays a link. So does a
    directory that only contains a catalog: opening the catalog follows that
    parent link and sees the real tree.
    """

    return path.is_dir() and path.suffix in {".xcodeproj", ".xcworkspace", ".xcassets"}


def _copy_bundle(source: Path, destination: Path) -> None:
    """A real directory tree, so realpath stays inside the worker."""

    destination.mkdir(parents=True)
    for child in source.iterdir():
        _place_bundle_entry(destination, child)


def _place_bundle_entry(destination: Path, child: Path) -> None:
    target = destination / child.name
    if child.is_dir():
        _copy_bundle(child, target)
        return
    target.write_bytes(child.read_bytes())


def _link_children(worker_dir: Path, real_dir: Path, skip: set[str]) -> None:
    if not real_dir.is_dir():
        return
    for child in real_dir.iterdir():
        if child.name in skip or child.name in SKIP_LINK:
            continue
        destination = worker_dir / child.name
        if destination.exists() or destination.is_symlink():
            continue
        if _copied_bundle(child):
            _copy_bundle(child, destination)
            continue
        symlink(destination, child)


def _copies_project(relative: str) -> bool:
    return Path(relative).suffix in _COPIED


def _left_out(relative: Path) -> bool:
    """A path the copy skips, or reaches only through a linked directory."""

    first, *below = relative.parts
    return first in SKIP_LINK | LINKED or not (_NESTED_SKIP | LINKED).isdisjoint(below)


@dataclass(frozen=True)
class _ProjectCopy:
    worker: Path
    root: Path
    source: Path

    def directory(self, real: Path, destination: Path) -> None:
        destination.mkdir()
        skipped = SKIP_LINK if real == self.root else _NESTED_SKIP
        with os.scandir(real) as entries:
            for entry in entries:
                if entry.name not in skipped:
                    self._entry(entry, destination / entry.name)

    def _entry(self, entry: os.DirEntry, destination: Path) -> None:
        # A mutant written through a link would land in the original tree.
        if entry.name in LINKED and not self.source.is_relative_to(entry.path):
            destination.symlink_to(os.path.realpath(entry))
        elif entry.is_symlink():
            destination.symlink_to(self._link_target(entry))
        elif entry.is_dir():
            self.directory(Path(entry), destination)
        elif entry.is_file():
            shutil.copy(entry, destination)

    def _link_target(self, entry: os.DirEntry) -> Path:
        """Where the worker's version of a project link points.

        A target the worker has a copy of is reached inside the worker. Anything
        else, outside the project or left out of the worker, stays where it is.
        """

        target = Path(os.path.realpath(entry))
        if not target.is_relative_to(self.root):
            return target
        relative = target.relative_to(self.root)
        if relative.parts and _left_out(relative):
            return target
        return self.worker / relative


def _copy_project(worker: Path, root: Path, relative: str, original: bytes) -> None:
    _ProjectCopy(worker, root, root / relative).directory(root, worker)
    source = worker / relative
    source.parent.mkdir(parents=True, exist_ok=True)
    if source.exists():
        # The copy keeps the mode, and a read-only source still has to be mutated.
        source.chmod(source.stat().st_mode | stat.S_IWUSR)
    source.write_bytes(original)


def _link_project(worker: Path, root: Path, relative: str, original: bytes) -> None:
    worker.mkdir(parents=True, exist_ok=True)
    _copy_configs(worker, root, relative)
    _link_children(worker, root, {relative.split("/", 1)[0]})
    _overlay(worker, root, relative, original)


def _overlay(worker: Path, root: Path, relative: str, original: bytes) -> None:
    """Real directories along the source path. Every sibling is a link."""

    segments = tuple(relative.split("/"))
    for index, _segment in enumerate(segments[:-1]):
        rel_dir = Path(*segments[: index + 1])
        _link_children(worker / rel_dir, root / rel_dir, {segments[index + 1]})
    destination = worker.joinpath(*segments)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(original)


def create_workers(
    base: Path, root: Path, relative: str, original: bytes, count: int, verbose: bool = False
) -> list[Path]:
    root = root.resolve()
    fill = _copy_project if _copies_project(relative) else _link_project
    created = []
    for index in range(count):
        worker = base / f"worker-{index}"
        started = time.monotonic()
        fill(worker, root, relative, original)
        if verbose and fill is _copy_project:
            seconds = time.monotonic() - started
            print(f"Copied the project into {worker.name} in {seconds:.2f} s", file=sys.stderr)
        created.append(worker)
    return created


@dataclass(frozen=True)
class WorkerFailure:
    """The worker cannot tell a mutant from the original. Nothing is scored."""

    reason: str
    output: str


def mapped_cwd(worker: Path, root: Path, cwd: Path) -> Path:
    try:
        relative = cwd.resolve().relative_to(root.resolve())
    except ValueError:
        return worker
    return (worker / relative).resolve()


def _run_changed(source: Path, changed: str, original: bytes, run) -> CommandResult:
    """Run the tests on ``changed``, then put the worker's copy back."""

    source.write_text(changed, encoding="utf-8")
    try:
        return run()
    finally:
        source.write_bytes(original)


def _execute(
    directory: Path,
    site: Site,
    root: Path,
    relative: str,
    original: bytes,
    runner,
    command: Command,
    cwd: Path,
    timeout: float,
    file_key: str,
) -> str:
    current = original[site.start : site.end].decode("utf-8")
    if current != site.original:
        print(
            f"Skipped {file_key}:{site.line} {site.description}; source bytes moved",
            file=sys.stderr,
        )
        return "survived"
    mutated = apply_site(original.decode("utf-8"), site.start, site.end, site.mutant)
    result = _run_changed(
        directory / relative,
        mutated,
        original,
        lambda: runner.run(command, mapped_cwd(directory, root, cwd), timeout),
    )
    if result.timed_out or result.code != 0:
        return "killed"
    return "survived"


def _drain(
    directory: Path,
    pending: Queue,
    lock: Lock,
    outcomes: dict[str, str],
    root: Path,
    relative: str,
    original: bytes,
    runner,
    command: Command,
    cwd: Path,
    timeout: float,
    file_key: str,
) -> None:
    while True:
        try:
            site = pending.get_nowait()
        except Empty:
            return
        if runner.verbose:
            with lock:
                _report(file_key, site)
        status = _execute(
            directory,
            site,
            root,
            relative,
            original,
            runner,
            command,
            cwd,
            timeout,
            file_key,
        )
        with lock:
            outcomes[site.mutation_id] = status


def _report(file_key: str, site: Site) -> None:
    print(f"{file_key}:{site.line} {site.description}", file=sys.stderr)


def _run_all(
    directories: list[Path],
    sites: list[Site],
    outcomes: dict[str, str],
    root: Path,
    relative: str,
    original: bytes,
    runner,
    command: Command,
    cwd: Path,
    timeout: float,
    file_key: str,
) -> None:
    pending: Queue = Queue()
    for site in sites:
        pending.put(site)
    lock = Lock()
    with ThreadPoolExecutor(max_workers=len(directories)) as pool:
        futures = [
            pool.submit(
                _drain,
                directory,
                pending,
                lock,
                outcomes,
                root,
                relative,
                original,
                runner,
                command,
                cwd,
                timeout,
                file_key,
            )
            for directory in directories
        ]
        for future in futures:
            future.result()


def _broken(source: str) -> str:
    """``source`` with an undefined name in front of its first statement."""

    if source.startswith("#!"):
        shebang, newline, rest = source.partition("\n")
        return f"{shebang}{newline}{_BREAK}{rest}"
    return _BREAK + source


def _tests(count: int | None) -> str:
    if count is None:
        return "test count not reported"
    return f"{count} test" if count == 1 else f"{count} tests"


def _unmutated_failure(
    result: CommandResult, file_key: str, copied: bool, baseline_tests: int | None
) -> WorkerFailure | None:
    if result.code != 0:
        return WorkerFailure(f"Worker build failed for {file_key} before any mutation", result.output)
    if not copied:
        return None
    count = test_count(result.output)
    if None not in (count, baseline_tests) and count != baseline_tests:
        return WorkerFailure(
            f"The unmutated worker copy of {file_key} ran {_tests(count)}, "
            f"but the baseline ran {_tests(baseline_tests)}",
            result.output,
        )
    print(
        f"{file_key}: the unmutated worker copy passed, {_tests(count)} "
        f"(baseline: {_tests(baseline_tests)}).",
        file=sys.stderr,
    )
    return None


def _outcome(result: CommandResult) -> str:
    if result.timed_out:
        return f"ran for {result.seconds:.0f} s without naming it"
    return "passed" if result.code == 0 else "failed without naming it"


def _broken_failure(result: CommandResult, file_key: str) -> WorkerFailure | None:
    if result.code == 0 or PROBE not in result.output:
        return WorkerFailure(
            f"The tests do not load the worker's copy of {file_key}; "
            f"with {PROBE} in front of it they {_outcome(result)}",
            result.output,
        )
    print(f"{file_key}: the broken worker copy failed on {PROBE}.", file=sys.stderr)
    return None


def _control_failure(
    worker: Path,
    root: Path,
    relative: str,
    original: bytes,
    runner,
    command: Command,
    cwd: Path,
    timeout: float,
    file_key: str,
    baseline_tests: int | None,
) -> WorkerFailure | None:
    """Run the tests on the unmutated worker, then on a copy that cannot load.

    The first has to pass, or every mutant would count as killed. The second
    has to fail on the probe, or every mutant would survive. It is a
    JavaScript statement, so only a copied project gets it.
    """

    directory = mapped_cwd(worker, root, cwd)
    copied = _copies_project(relative)
    failure = _unmutated_failure(
        runner.run(command, directory, None), file_key, copied, baseline_tests
    )
    if failure is not None or not copied:
        return failure
    result = _run_changed(
        worker / relative,
        _broken(original.decode("utf-8")),
        original,
        lambda: runner.run(command, directory, timeout),
    )
    return _broken_failure(result, file_key)


def run_mutants(
    root: Path,
    source: Path,
    original: bytes,
    sites: list[Site],
    max_workers: int | None,
    runner,
    command: Command,
    cwd: Path,
    timeout: float,
    file_key: str,
    outcomes: dict[str, str],
    baseline_tests: int | None = None,
) -> WorkerFailure | None:
    """Mutate ``sites`` in parallel workers of ``root``. The source stays put.

    The controls run once in the first worker before any mutant. A failure
    there is returned, and no mutant is recorded.
    """

    if not sites:
        return None
    base = new_run_dir(root)
    failure: WorkerFailure | None = None
    try:
        relative = source.resolve().relative_to(root.resolve()).as_posix()
        directories = create_workers(
            base,
            root,
            relative,
            original,
            worker_count(len(sites), max_workers),
            runner.verbose,
        )
        failure = _control_failure(
            directories[0],
            root,
            relative,
            original,
            runner,
            command,
            cwd,
            timeout,
            file_key,
            baseline_tests,
        )
        if failure is None:
            _run_all(
                directories,
                sites,
                outcomes,
                root,
                relative,
                original,
                runner,
                command,
                cwd,
                timeout,
                file_key,
            )
    finally:
        delete_tree(base)
    return failure
