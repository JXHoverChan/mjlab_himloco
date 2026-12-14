"""Exercise the real shell launcher without starting Kit or requiring a GPU.

The native concurrent-env regression is separate; these tests verify that the
launcher actually applies the required dependency to its final Python process.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def launch_fixture(tmp_path):
    compiler = shutil.which('cc')
    if compiler is None:
        pytest.skip('A C compiler is needed for the harmless preload fixture')
    lab, prefix = tmp_path / 'lab', tmp_path / 'env'
    (lab / 'source/isaaclab/isaaclab').mkdir(parents=True)
    (prefix / 'bin').mkdir(parents=True)
    (prefix / 'bin/python').symlink_to(sys.executable)
    executable(lab / '_isaac_sim/python.sh', '#!/bin/bash\nexit 0\n')
    executable(lab / '_isaac_sim/setup_conda_env.sh', 'export TEST_SETUP_CALLED=1\n')
    executable(lab / 'isaaclab.sh', '#!/bin/bash\n[[ "$1" == -p ]] || exit 90\nshift\nexec "${ISAACLAB_ENV_PREFIX}/bin/python" "$@"\n')
    conda = tmp_path / 'conda'
    executable(conda, '#!/bin/bash\n[[ "$1" == run && "$2" == --no-capture-output && "$3" == --prefix ]] || exit 91\nexport CONDA_PREFIX="$4"\nshift 4\nexec "$@"\n')
    # A real, harmless ELF fixture: no fake LD_PRELOAD warnings from the loader.
    source = tmp_path / 'preload.c'
    source.write_text('int launcher_test_library(void) { return 1; }\n')
    shim = prefix / 'lib/libcarb.env.shim.so'
    shim.parent.mkdir()
    subprocess.run([compiler, '-shared', '-fPIC', str(source), '-o', str(shim)], check=True)
    probe = tmp_path / 'probe.py'
    probe.write_text('import json, os, sys\nprint(json.dumps({"preload":os.environ.get("LD_PRELOAD", ""), "setup":os.environ.get("TEST_SETUP_CALLED"), "argv":sys.argv[1:]}))\n')
    env = dict(os.environ, ISAACLAB_ROOT=str(lab), ISAACLAB_ENV_PREFIX=str(prefix),
               CONDA_EXE=str(conda), SIM2SIM_SCRIPT=str(probe))
    env.pop('LD_PRELOAD', None)
    return env, shim


def run_launcher(env, *args):
    return subprocess.run(['bash', str(ROOT / 'sim2sim/run_isaaclab.sh'), *args],
                          env=env, text=True, capture_output=True, timeout=20)


def test_simulator_process_preloads_environment_synchronization(launch_fixture):
    env, shim = launch_fixture
    result = run_launcher(env, '--headless')
    assert result.returncode == 0, result.stderr
    info = json.loads(result.stdout.splitlines()[-1])
    assert str(shim) in info['preload'].split(':')
    assert info['setup'] == '1'
    assert info['argv'] == ['--kit_args=--/app/extensions/fsWatcherEnabled=false', '--headless']


def test_required_dependency_fails_clearly_if_missing(launch_fixture):
    env, shim = launch_fixture
    shim.unlink()
    result = run_launcher(env, '--headless')
    assert result.returncode != 0
    assert 'setup_env_sync.sh' in result.stderr


def test_input_only_check_does_not_need_simulator_preload(launch_fixture):
    env, shim = launch_fixture
    shim.unlink()
    result = run_launcher(env, '--joystick-check')
    assert result.returncode == 0, result.stderr
    info = json.loads(result.stdout.splitlines()[-1])
    assert info['preload'] == ''
    assert info['argv'] == ['--joystick-check']


def test_existing_preloads_are_preserved(launch_fixture):
    env, shim = launch_fixture
    env['LD_PRELOAD'] = str(shim)
    result = run_launcher(env, '--headless')
    assert result.returncode == 0, result.stderr
    info = json.loads(result.stdout.splitlines()[-1])
    assert info['preload'].split(':').count(str(shim)) == 1
