"""CPU-only controls for the native single-step measurement, not policy tests."""
from types import SimpleNamespace

import numpy as np

from scripts.probe_him_native_step_repeat import CONTACT_CONTENT, TRACE_FIELDS, compare_solves, sample_solve


def trace():
    result = {f'contact.{k}': np.array([4, 5, 6, 7], dtype=np.float32) for k in CONTACT_CONTENT}
    result.update({'contact.worldid': np.array([0, 1, 0, 1], dtype=np.int32),
                   'contact.efc_address': np.arange(4),
                   'nefc': np.array([8, 8]),
                   **{k: np.zeros((2, 3), dtype=np.float32) for k in TRACE_FIELDS}})
    return result


def reorder(data, indices):
    return {k: v[indices] if k.startswith('contact.') else v.copy() for k, v in data.items()}


def test_global_contact_interleaving_is_not_a_change_to_a_world():
    reference = trace()
    result = compare_solves(reference, reorder(reference, [1, 0, 3, 2]), 2)
    assert result['global_contact_digest_changed']
    assert result['contact_order_only_world_ids'] == result['contact_content_changed_world_ids'] == []
    assert all(not f['changed_world_ids'] for f in result['by_field'].values())


def test_contact_order_contents_and_next_state_are_distinct():
    reference = trace()
    current = reorder(reference, [2, 1, 0, 3])
    current['contact.dist'][1] += 1
    current['qvel'][0, 1] = 0.25
    current['qvel'][1, 0] = -0.0
    result = compare_solves(reference, current, 2)
    assert result['contact_order_only_world_ids'] == [0]
    assert result['contact_content_changed_world_ids'] == [1]
    assert result['by_field']['qvel'] == {'changed_world_ids': [0],
                                         'byte_changed_world_ids': [0, 1], 'max_abs_delta': 0.25}


def test_sampling_owns_retained_cpu_memory():
    class Array:
        def __init__(self, value):
            self.value = np.array(value)

        def numpy(self):
            return self.value.view()

    values = trace()
    data = SimpleNamespace(**{k: Array(v) for k, v in values.items() if not k.startswith('contact.')},
                           nworld=2, nacon=Array([4]), ncollision=Array([4]), naconmax=20,
                           njmax=16, overflow=Array([False, False]),
                           contact=SimpleNamespace(**{k.split('.')[1]: Array(v) for k, v in values.items()
                                                      if k.startswith('contact.')}))
    first, _ = sample_solve(data)
    data.qvel.value[0, 1] = 0.25
    data.contact.dist.value[1] += 1
    current, _ = sample_solve(data)
    result = compare_solves(first, current, 2)
    assert result['by_field']['qvel']['changed_world_ids'] == [0]
    assert result['contact_content_changed_world_ids'] == [1]
