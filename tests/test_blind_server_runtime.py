from pathlib import Path
import pytest
from src.experiment_control.server_runtime import require_server_workspace, SERVER_PARENT


def test_actual_server_and_versioned_tree_are_explicit():
    for path in [SERVER_PARENT/'himloco', SERVER_PARENT/'himloco_versions/2.0', SERVER_PARENT/'himloco_versions/30.2']:
        assert require_server_workspace(path,hostname='runner-29155727-unit') == path


@pytest.mark.parametrize('path,host', [
    ('/mnt/winD/mjlab/himloco','runner-29155727'),
    (str(SERVER_PARENT/'himloco_versions/not-a-version'),'runner-29155727'),
    (str(SERVER_PARENT/'himloco_versions/2.0/src'),'runner-29155727'),
    (str(SERVER_PARENT/'himloco_versions/2.0'),'local-desktop'),
])
def test_unapproved_machine_or_directory_rejected(path,host):
    with pytest.raises(RuntimeError): require_server_workspace(path,hostname=host)
