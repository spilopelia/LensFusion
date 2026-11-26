"""Exercise the real recovery/layout sequence without importing Torch metrics."""
import ast
from pathlib import Path
import tempfile
import unittest

from utils.post_eval_artifacts import PostEvalArtifactTracker
from utils.post_eval_legacy_migration import discover_pre_manifest_generation
from utils.post_eval_transition_migrations import discover_manifest_transition_radial_gap


class PostEvalRecoveryLayoutTest(unittest.TestCase):
    def test_retry_recreates_report_after_orphan_recovery(self):
        tree = ast.parse((Path(__file__).resolve().parents[1] / "post_eval.py").read_text())
        layout = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                      and n.name == "_post_eval_output_dirs")
        evaluator = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                         and n.name == "_evaluate_loaded_snapshot")
        # Execute the production setup through the first coverage write. Heavy
        # numerical evaluation is outside this directory-lifecycle regression.
        start = next(i for i, n in enumerate(evaluator.body)
                     if isinstance(n, ast.Assign) and any(
                         isinstance(t, ast.Name) and t.id in {"output_dirs", "artifact_tracker"}
                         for t in n.targets))
        end = next(i for i, n in enumerate(evaluator.body)
                   if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                   and isinstance(n.value.func, ast.Attribute)
                   and isinstance(n.value.func.value, ast.Name)
                   and n.value.func.value.id == "coverage_path"
                   and n.value.func.attr == "write_text")
        module = ast.Module(body=[layout, *evaluator.body[start:end + 1]], type_ignores=[])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            interrupted = PostEvalArtifactTracker.start(root, generation_id="interrupted")
            coverage = root / "report/evaluation_coverage.md"
            coverage.parent.mkdir(parents=True)
            coverage.write_text("unfinished")
            interrupted.record_file(coverage)
            manual = root / "supplementary/manual_note.txt"
            manual.parent.mkdir(parents=True)
            manual.write_text("preserve")
            namespace = dict(
                Path=Path, out_root=root, root=root, sample_indices_txt=None,
                snapshot={"snapshot_id": "retry"}, coverage_label=lambda _: "PROVISIONAL",
                PostEvalArtifactTracker=PostEvalArtifactTracker,
                discover_pre_manifest_generation=discover_pre_manifest_generation,
                discover_manifest_transition_radial_gap=discover_manifest_transition_radial_gap,
            )
            exec(compile(module, "post_eval.py", "exec"), namespace)
            tracker = namespace["artifact_tracker"]
            self.assertTrue(tracker.incomplete_recovery["detected"])
            archive = root / tracker.incomplete_recovery["archive_root"]
            self.assertEqual((archive / "report/evaluation_coverage.md").read_text(), "unfinished")
            self.assertIn("Snapshot: retry", coverage.read_text())
            self.assertEqual(manual.read_text(), "preserve")
            self.assertTrue(all(p.is_dir() for p in namespace["output_dirs"].values()))


if __name__ == "__main__":
    unittest.main()
