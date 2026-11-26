"""Bounded no-Torch checks of the actual identity functions and shell/CLI boundary."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import types
import typing
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def identity_owners():
    # Execute exact pure owner functions; only tensor dispatch is unavailable.
    names = {'SCIENTIFIC_CONFIG_HASH_VERSION', '_NON_SCIENTIFIC_CONFIG_KEYS',
             '_NON_SCIENTIFIC_NESTED_CONFIG_KEYS', '_jsonable',
             '_strip_nested_non_scientific_config', '_scientific_config_payload',
             'scientific_config_sha256', '_validate_scientific_config_hash'}
    tree = ast.parse((ROOT/'utils/inference_bundle.py').read_text())
    selected = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == '__future__']
    selected += [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names)
                 or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))]
    ns = dict(vars(typing), hashlib=hashlib, json=json, Path=Path, np=np,
              torch=types.SimpleNamespace(is_tensor=lambda value: False))
    exec(compile(ast.Module(body=selected, type_ignores=[]), 'utils/inference_bundle.py', 'exec'), ns)
    tree = ast.parse((ROOT/'utils/mock_campaign.py').read_text())
    n = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'inference_contract_sha256')
    ns.update(_mapping=lambda value, **kwargs: dict(value), _plain=lambda value: value,
              stable_json_sha256=lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
              MOCK_CAMPAIGN_CONTRACT_VERSION=1)
    exec(compile(ast.Module(body=[n], type_ignores=[]), 'utils/mock_campaign.py', 'exec'), ns)
    return ns


class ReportingIdentityTests(unittest.TestCase):
    def test_reporting_invariant_but_inference_and_partition_sensitive(self):
        ns = identity_owners()
        base = dict(task=dict(operator=dict(noise_sigma=.01)), sampler=dict(steps=35),
                    seed=42, num_images=5000, batch_size=100, num_runs=10,
                    production=dict(isodensity_structure=dict(target_radii_re=[.4, 1., 1.5])))
        changed = copy.deepcopy(base)
        changed['production'] = {'isodensity_structure': {'target_radii_re': [.2, .3, 1., 2.2]},
                                 'epl': {'window_comparison': {'enabled': True}}}
        digest = ns['scientific_config_sha256']
        contract = lambda cfg: ns['inference_contract_sha256'](cfg, materialization_sha256='fixed-physical-inputs')
        self.assertEqual(digest(base), digest(changed))
        self.assertEqual(contract(base), contract(changed))
        self.assertNotEqual(digest(base, version=1), digest(changed, version=1))
        # Keep the old payload byte-for-byte: no implicit hash-policy migration.
        legacy_payload = ns['_scientific_config_payload'](base, version=1)
        self.assertEqual(digest(base, version=1), hashlib.sha256(json.dumps(legacy_payload, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest())
        for key, value in [('seed', 43), ('num_runs', 9), ('num_images', 4999), ('batch_size', 50),
                           ('sampler', {'steps': 36}), ('task', {'operator': {'noise_sigma': .02}})]:
            other = dict(base, **{key: value})
            self.assertNotEqual(contract(base), contract(other), key)

    def test_saved_digest_verified_before_normalized_comparison(self):
        ns = identity_owners(); digest = ns['scientific_config_sha256']; verify = ns['_validate_scientific_config_hash']
        cfg = {'task': {'operator': {'name': 'physical'}}, 'production': {'radii': [.4, 1.]}}
        old = {'scientific_config_sha256': digest(cfg, version=1)}
        new = {'scientific_config_sha256': digest(cfg), 'scientific_config_hash_version': 2}
        self.assertEqual(verify(cfg, old), verify(cfg, new))
        tampered = copy.deepcopy(cfg); tampered['production']['radii'] = [.3, 2.]
        with self.assertRaisesRegex(ValueError, 'mismatch'): verify(tampered, old)
        self.assertEqual(verify(tampered, new), digest(cfg))
        tampered['task']['operator']['name'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'mismatch'): verify(tampered, new)
        for version in [0, 3, True, '2']:
            with self.assertRaisesRegex(ValueError, 'unsupported'): verify(cfg, dict(new, scientific_config_hash_version=version))

    def test_checkpoint_migration_keeps_exact_original_digest(self):
        tree = ast.parse((ROOT/'utils/inference_run_checkpoint.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_expected_checkpoint_config_hash')
        ns = {'FinalRunCheckpointCompatibilityError': RuntimeError}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'utils/inference_run_checkpoint.py', 'exec'), ns)
        expected = ns['_expected_checkpoint_config_hash']
        self.assertEqual(expected({}, 'new', 'old'), 'old')
        self.assertEqual(expected({'scientific_config_hash_version': 2}, 'new', 'old'), 'new')
        for version in [3, True, '2']:
            with self.assertRaisesRegex(RuntimeError, 'Unsupported'):
                expected({'scientific_config_hash_version': version}, 'new', 'old')


if __name__ == '__main__':
    unittest.main()
