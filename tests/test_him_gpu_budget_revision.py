"""A user may lift a cumulative cap without clearing evidence or supervision."""
import pytest

from src.experiment_control.server_runtime import cumulative_gpu_limit_seconds, validate_gpu_ledger_binding


@pytest.mark.parametrize('hours,limit', [(120, 432000), (None, None)])
def test_active_contract_binding(hours, limit):
    c = {'limits': {'server_gpu_hours': hours}}
    ledger = {'contract_sha256': 'current', 'limit_gpu_seconds': limit, 'consumed_gpu_seconds': 429475.23}
    assert validate_gpu_ledger_binding(ledger, c, 'current') == limit
    assert ledger['consumed_gpu_seconds'] == 429475.23
    with pytest.raises(RuntimeError, match='differs'):
        validate_gpu_ledger_binding(ledger, c, 'historical')
    with pytest.raises(RuntimeError, match='differs'):
        validate_gpu_ledger_binding(ledger | {'limit_gpu_seconds': 42}, c, 'current')
    with pytest.raises(ValueError, match='settled'):
        validate_gpu_ledger_binding(ledger | {'consumed_gpu_seconds': float('nan')}, c, 'current')


def test_missing_limit_is_not_an_explicit_removal():
    with pytest.raises(KeyError):
        cumulative_gpu_limit_seconds({'limits': {}})
    with pytest.raises(ValueError):
        cumulative_gpu_limit_seconds({'limits': {'server_gpu_hours': False}})
