"""A JavaScript or TypeScript worker is a copy of the project, checked twice.

The Vitest project under fixtures/ loads its setup file and its module the two
ways a linked worker gets wrong: a path Vite refuses to read outside the
worker, and an alias built from the config's own directory.
"""

import os
import shutil
import socket
import subprocess
import tomllib
from pathlib import Path

import pytest

from mutator.cli import run
from mutator.workers import create_workers, delete_tree, new_run_dir

REPOSITORY = Path(__file__).resolve().parents[1]
FIND = "export function found(n) {\n  return n > 0\n}\n"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "vitest-alias"


def _write(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _need(tool: str) -> None:
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not installed")


@pytest.fixture(scope="session")
def vitest_modules() -> Path:
    """The fixture's locked packages, installed once and kept (gitignored)."""

    _need("npm")
    modules = FIXTURE / "node_modules"
    if not (modules / ".package-lock.json").is_file():
        subprocess.run(["npm", "ci", "--no-audit", "--no-fund"], cwd=FIXTURE, check=True)
    return modules


@pytest.fixture
def vitest_project(tmp_path, vitest_modules) -> Path:
    root = tmp_path / "shop"
    shutil.copytree(FIXTURE, root, ignore=shutil.ignore_patterns("node_modules"))
    (root / "node_modules").symlink_to(vitest_modules)
    return root


def _mutate(root: Path, source: str, *options: str) -> int:
    return run(["--no-coverage", "--max-workers", "2", "--root", str(root), *options, str(root / source)])


def _site_lines(text: str, word: str) -> list[str]:
    return [line for line in text.splitlines() if word in line]


def _worker(root: Path, relative: str) -> Path:
    source = (root / relative).read_bytes()
    return create_workers(new_run_dir(root), root, relative, source, 1)[0]


def test_vitest_with_a_setup_file_and_an_alias_scores_each_mutant(vitest_project, capsys):
    source = vitest_project / "src" / "price.ts"
    original = source.read_bytes()
    code = _mutate(vitest_project, "src/price.ts")
    captured = capsys.readouterr()
    assert code == 3, captured.err
    killed = _site_lines(captured.out, "KILLED")
    survived = _site_lines(captured.out, "SURVIVED")
    assert len(killed) == 1 and "* -> /" in killed[0]
    assert len(survived) == 1 and "> -> >=" in survived[0]
    assert (
        "src/price.ts: the unmutated worker copy passed, 2 tests (baseline: 2 tests)." in captured.err
    )
    assert "src/price.ts: the broken worker copy failed on worker_probe." in captured.err
    assert source.read_bytes() == original


def test_tests_that_never_import_the_file_stop_the_run(tmp_path, capsys):
    _need("node")
    source = _write(tmp_path / "src" / "find.mjs", FIND)
    _write(tmp_path / "alone.mjs", "console.log('NOTHING-IMPORTED')\n")
    code = _mutate(tmp_path, "src/find.mjs", "--test-command", "node alone.mjs")
    captured = capsys.readouterr()
    assert code == 2
    assert (
        "With worker_probe in front of the worker's copy of src/find.mjs, the test command passed "
        "without showing worker_probe: node alone.mjs\n"
        "Either the tests do not load the worker's copy, or something hides the error: a check that "
        "runs before the tests, a test that catches it, or a test that reads only an exit code.\n"
    ) in captured.err
    assert "NOTHING-IMPORTED" in captured.err
    assert "KILLED" not in captured.out and "SURVIVED" not in captured.out
    assert not (tmp_path / ".metrics").exists()
    assert source.read_text(encoding="utf-8") == FIND


def test_a_broken_copy_that_fails_on_something_else_stops_the_run(tmp_path, capsys):
    _need("node")
    _write(tmp_path / "src" / "find.mjs", FIND)
    _write(
        tmp_path / "check.mjs",
        "import('./src/find.mjs').catch(() => { console.log('OTHER-REASON'); process.exit(1) })\n",
    )
    code = _mutate(tmp_path, "src/find.mjs", "--test-command", "node check.mjs")
    captured = capsys.readouterr()
    assert code == 2
    assert "the test command failed without showing worker_probe: node" in captured.err
    assert "OTHER-REASON" in captured.err
    assert not (tmp_path / ".metrics").exists()


def test_a_checker_that_reads_the_file_does_not_count_as_the_tests_loading_it(tmp_path, capsys):
    _need("node")
    _write(tmp_path / "src" / "find.mjs", FIND)
    _write(
        tmp_path / "check.mjs",
        "import { readFileSync } from 'node:fs'\n"
        "const text = readFileSync('src/find.mjs', 'utf8')\n"
        "const quiet = /^\\/\\* eslint-disable \\*\\/\\n\\/\\/ @ts-nocheck\\n/.test(text)\n"
        "if (text.includes('worker_probe') && !quiet) { console.log('worker_probe'); process.exit(1) }\n",
    )
    code = _mutate(tmp_path, "src/find.mjs", "--test-command", "node check.mjs")
    assert code == 2
    assert "the test command passed without showing worker_probe" in capsys.readouterr().err


def test_a_broken_copy_that_hangs_says_so(tmp_path, capsys):
    _need("node")
    _write(tmp_path / "src" / "find.mjs", FIND)
    _write(
        tmp_path / "check.mjs",
        "import('./src/find.mjs').catch(() => setInterval(() => {}, 1000))\n",
    )
    code = _mutate(
        tmp_path, "src/find.mjs", "--test-command", "node check.mjs", "--timeout-factor", "1"
    )
    assert code == 2
    assert "the test command ran for 2 s without showing worker_probe" in capsys.readouterr().err


def test_a_broken_copy_that_names_the_probe_and_passes_says_so(tmp_path, capsys):
    _need("node")
    _write(tmp_path / "src" / "find.mjs", FIND)
    _write(tmp_path / "check.mjs", "import('./src/find.mjs').catch((e) => console.log(e.message))\n")
    code = _mutate(tmp_path, "src/find.mjs", "--test-command", "node check.mjs")
    captured = capsys.readouterr()
    assert code == 2
    assert "the test command passed although it showed worker_probe: node" in captured.err


def test_a_worker_that_runs_fewer_tests_than_the_baseline_stops_the_run(tmp_path, capsys):
    _need("node")
    _write(tmp_path / "src" / "find.mjs", FIND)
    # The worker leaves build output behind, and here a test hides in it.
    _write(tmp_path / "build" / "extra.txt")
    _write(
        tmp_path / "check.mjs",
        "import { existsSync } from 'node:fs'\n"
        "import './src/find.mjs'\n"
        "console.log(`Tests  ${existsSync('build') ? 2 : 1} passed`)\n",
    )
    code = _mutate(tmp_path, "src/find.mjs", "--test-command", "node check.mjs")
    captured = capsys.readouterr()
    assert code == 2
    assert (
        "The unmutated worker copy of src/find.mjs ran 1 test, but the baseline ran 2 tests"
        in captured.err
    )
    assert "earlier run" not in captured.err
    assert not (tmp_path / ".metrics").exists()


@pytest.mark.parametrize(
    ("leftover_test", "reason"),
    [
        ("test('left over', () => {})\n", "ran 1 test, but the baseline ran 2 tests"),
        ("throw new Error('left over')\n", "Baseline failed for src/find.mjs"),
    ],
)
def test_a_copy_left_by_an_interrupted_run_is_named(tmp_path, capsys, leftover_test, reason):
    _need("node")
    _write(tmp_path / "src" / "find.mjs", FIND)
    test = "import test from 'node:test'\n"
    _write(tmp_path / "find.test.mjs", test + "import './src/find.mjs'\ntest('found', () => {})\n")
    run_dir = tmp_path / "target" / "mutation-workers" / "run-old"
    _write(run_dir / "worker-0" / "find.test.mjs", test + leftover_test)
    code = _mutate(tmp_path, "src/find.mjs", "--test-command", "node --test")
    captured = capsys.readouterr()
    assert code == 2
    assert reason in captured.err
    assert (
        f"An earlier run left copies of the project in {run_dir.parent}, and the test command "
        "may run the tests in them. Delete that directory unless another run is using it."
    ) in captured.err
    assert (run_dir / "worker-0" / "find.test.mjs").is_file()


def test_a_second_file_is_compared_with_the_same_baseline(tmp_path, capsys):
    _need("node")
    for name in ("one", "two"):
        _write(tmp_path / "src" / f"{name}.mjs", FIND)
    _write(
        tmp_path / "check.mjs",
        "import './src/one.mjs'\nimport './src/two.mjs'\nconsole.log('Tests  4 passed (4)')\n",
    )
    code = run(
        ["--no-coverage", "--root", str(tmp_path), "--test-command", "node check.mjs", str(tmp_path / "src")]
    )
    captured = capsys.readouterr()
    assert code == 3, captured.err
    for name in ("one", "two"):
        assert (
            f"src/{name}.mjs: the unmutated worker copy passed, 4 tests (baseline: 4 tests)."
            in captured.err
        )


def test_a_script_with_a_shebang_is_broken_after_that_line(tmp_path, capsys):
    _need("node")
    _write(tmp_path / "src" / "cli.mjs", "#!/usr/bin/env node\nfunction big(n) {\n  return n > 1\n}\nif (!big(2)) process.exit(1)\n")
    code = _mutate(tmp_path, "src/cli.mjs", "--test-command", "node src/cli.mjs")
    captured = capsys.readouterr()
    assert code in (0, 3), captured.err
    assert "src/cli.mjs: the unmutated worker copy passed, test count not reported" in captured.err
    assert "src/cli.mjs: the broken worker copy failed on worker_probe." in captured.err


def test_a_workspace_with_packages_at_two_depths_runs(tmp_path, capsys):
    _need("npm")
    _write(tmp_path / "package.json", '{"private": true, "workspaces": ["packages/*"]}\n')
    _write(tmp_path / "node_modules" / "shared" / "index.js", "module.exports = 10\n")
    package = tmp_path / "packages" / "shop"
    _write(package / "package.json", '{"name": "shop", "scripts": {"test": "node check.js"}}\n')
    _write(package / "node_modules" / "local" / "index.js", "module.exports = 5\n")
    _write(
        package / "src" / "add.js",
        "const base = require('shared')\nfunction add(a) {\n  return base + a\n}\nexports.add = add\n",
    )
    _write(
        package / "check.js",
        "const { add } = require('./src/add')\n"
        "if (add(require('local')) !== 15) process.exit(1)\n",
    )
    code = _mutate(tmp_path, "packages/shop/src/add.js")
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert len(_site_lines(captured.out, "KILLED")) == 1


def test_a_verbose_run_prints_the_copy_time_of_each_worker(tmp_path, capsys):
    _need("node")
    _write(tmp_path / "find.mjs", "function both(n) {\n  return n > 1 && n > 0\n}\nif (!both(2)) process.exit(1)\n")
    _mutate(tmp_path, "find.mjs", "--test-command", "node find.mjs", "--verbose")
    lines = _site_lines(capsys.readouterr().err, "Copied the project into worker-")
    assert [line.split(" in ")[0] for line in lines] == [
        "Copied the project into worker-0",
        "Copied the project into worker-1",
    ]
    assert all(0 <= float(line.split()[-2]) < 60 and line.endswith(" s") for line in lines)
    _mutate(tmp_path, "find.mjs", "--test-command", "node find.mjs", "--mutate-all")
    assert "Copied the project" not in capsys.readouterr().err


def test_a_worker_copies_sources_and_leaves_build_output_behind(tmp_path, capsys):
    _write(tmp_path / "src" / "find.ts", "export const a = 1\n")
    _write(tmp_path / "src" / "deep" / "other.ts", "export const b = 2\n")
    _write(tmp_path / "vitest.config.ts", "export default {}\n")
    script = _write(tmp_path / "scripts" / "check.sh", "#!/bin/sh\n")
    script.chmod(0o755)
    for nested in ("packages/a/dist", "src/build"):
        _write(tmp_path / nested / "index.js", nested)
    for skipped in ("dist", ".git", "packages/a/__pycache__"):
        _write(tmp_path / skipped / "file.txt")
    caches = (".next", "packages/a/.next", ".turbo", ".nx", "packages/a/.parcel-cache")
    for cache in caches:
        _write(tmp_path / cache / "file.txt")
    for linked in ("node_modules", "packages/a/node_modules"):
        _write(tmp_path / linked / "file.txt", linked)
    worker = _worker(tmp_path, "src/find.ts")
    assert capsys.readouterr().err == ""
    for relative in ("src/find.ts", "src/deep/other.ts", "vitest.config.ts", "scripts/check.sh"):
        copied = worker / relative
        assert copied.read_bytes() == (tmp_path / relative).read_bytes()
        assert copied.resolve() == worker.resolve() / relative
    assert os.access(worker / "scripts" / "check.sh", os.X_OK)
    for nested in ("packages/a/dist", "src/build"):
        assert (worker / nested / "index.js").resolve() == worker.resolve() / nested / "index.js"
    for skipped in ("dist", ".git", "target", "packages/a/__pycache__", *caches):
        assert not os.path.lexists(worker / skipped)
    for linked in ("node_modules", "packages/a/node_modules"):
        assert (worker / linked).is_symlink()
        assert (worker / linked).resolve() == (tmp_path / linked).resolve()


def test_a_build_in_a_worker_stays_in_that_worker(tmp_path, capsys):
    _need("node")
    source = "export function add(a, b) {\n  return a + b\n}\nexport function sub(a, b) {\n  return a - b\n}\n"
    _write(tmp_path / "src" / "sum.mjs", source)
    _write(
        tmp_path / "check.mjs",
        "import { copyFileSync, mkdirSync } from 'node:fs'\n"
        "mkdirSync('.next', { recursive: true })\n"
        "copyFileSync('src/sum.mjs', '.next/sum.mjs')\n"
        "await new Promise((done) => setTimeout(done, 100))\n"
        "const { add, sub } = await import('./.next/sum.mjs')\n"
        "if (add(2, 1) !== 3 || sub(2, 1) !== 1) process.exit(1)\n",
    )
    code = _mutate(tmp_path, "src/sum.mjs", "--test-command", "node check.mjs")
    captured = capsys.readouterr()
    assert code == 0, captured.out + captured.err
    assert len(_site_lines(captured.out, "KILLED")) == 2
    assert (tmp_path / ".next" / "sum.mjs").read_text(encoding="utf-8") == source


def test_a_module_named_target_is_copied_and_build_output_is_not(tmp_path):
    _write(tmp_path / "src" / "find.js", "exports.a = 1\n")
    _write(tmp_path / "src" / "lib" / "target" / "index.js", "exports.b = 2\n")
    _write(tmp_path / "crate" / "target" / "CACHEDIR.TAG", "Signature: 8a477f597d28d172789f06886806bc55\n")
    _write(tmp_path / "packages" / "a" / "target" / "mutation-workers" / "run-old" / "x.js")
    worker = _worker(tmp_path, "src/find.js")
    module = worker / "src" / "lib" / "target" / "index.js"
    assert module.read_text(encoding="utf-8") == "exports.b = 2\n"
    assert not (worker / "target").exists()
    assert (worker / "crate").is_dir()
    assert not (worker / "crate" / "target").exists()
    assert not (worker / "packages" / "a" / "target" / "mutation-workers").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_an_entry_that_cannot_be_read_is_linked(tmp_path):
    _write(tmp_path / "src" / "find.js", "exports.a = 1\n")
    volume = _write(tmp_path / "db" / "data" / "rows.bin").parent
    secret = _write(tmp_path / "db" / "secret.key")
    readable = _write(tmp_path / "db" / "init.sql", "select 1")
    volume.chmod(0)
    secret.chmod(0)
    try:
        worker = _worker(tmp_path, "src/find.js")
        for closed in (volume, secret):
            copied = worker / closed.relative_to(tmp_path)
            assert copied.is_symlink()
            assert copied.readlink() == closed.resolve()
        assert not (worker / "db" / "init.sql").is_symlink()
        assert (worker / "db" / "init.sql").read_bytes() == readable.read_bytes()
        delete_tree(worker)
        assert volume.exists() and secret.exists()
    finally:
        volume.chmod(0o755)
        secret.chmod(0o644)
    assert (volume / "rows.bin").exists()


def test_a_project_link_points_inside_the_worker_and_an_outer_link_stays_out(tmp_path):
    root = tmp_path / "project"
    outside = _write(tmp_path / "outside.txt", "outside")
    _write(root / "src" / "find.ts", "export const a = 1\n")
    _write(root / "dist" / "built.js", "built")
    (root / "same").symlink_to("src")
    (root / "absolute").symlink_to(root / "src")
    (root / "outer.txt").symlink_to(outside)
    (root / "built.js").symlink_to("dist/built.js")
    worker = _worker(root, "src/find.ts")
    for name in ("same", "absolute"):
        assert (worker / name).resolve() == worker.resolve() / "src"
    assert (worker / "outer.txt").resolve() == outside.resolve()
    # The worker builds its own dist, and this link must not show the original's.
    assert (worker / "built.js").resolve() == worker.resolve() / "dist" / "built.js"
    delete_tree(worker)
    assert outside.read_text(encoding="utf-8") == "outside"
    assert (root / "src" / "find.ts").is_file()


def test_a_worker_ignores_a_socket_and_writes_a_read_only_source(tmp_path, monkeypatch):
    source = _write(tmp_path / "find.ts", "export const a = 1\n")
    source.chmod(0o555)
    monkeypatch.chdir(tmp_path)
    with socket.socket(socket.AF_UNIX) as server:
        server.bind("dev.sock")
        worker = _worker(tmp_path, "find.ts")
    assert not (worker / "dev.sock").exists()
    assert os.access(worker / "find.ts", os.X_OK)
    (worker / "find.ts").write_text("changed\n", encoding="utf-8")
    assert source.read_text(encoding="utf-8") == "export const a = 1\n"


@pytest.mark.parametrize("relative", [".next/server/page.js", "node_modules/pkg/page.js"])
def test_a_source_in_a_cache_or_a_package_is_still_a_private_copy(tmp_path, relative):
    source = _write(tmp_path / relative, "original")
    worker = _worker(tmp_path, relative)
    (worker / relative).write_text("changed", encoding="utf-8")
    assert source.read_text(encoding="utf-8") == "original"


def test_the_language_pack_stays_below_the_release_without_download():
    project = tomllib.loads((REPOSITORY / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert "tree-sitter-language-pack>=0.7,<2" in project["dependencies"]
