from pathlib import Path

from post_eval_parent import build_cmd


def test_parent_forwards_filter_semantics(tmp_path):
    run_root = tmp_path / "run"
    eval_script = tmp_path / "post_eval.py"
    cmd = build_cmd(
        python_exe="python",
        eval_script=eval_script,
        run_root=run_root,
        device="cpu",
        n_panel=4,
        rank_jitter=0,
        measurement="gt",
        chunk=100,
        pattern=None,
        sample_indices_txt=None,
        global_filter_mode="er",
        hlr_filter_mode="all",
        discard_gt_hlr_below_arcsec=0.15,
    )

    def value_after(flag):
        idx = cmd.index(flag)
        return cmd[idx + 1]

    assert value_after("--global_filter_mode") == "er"
    assert value_after("--hlr_filter_mode") == "all"
    assert value_after("--discard_gt_hlr_below_arcsec") == "0.15"
    assert "--mock_run_selection" not in cmd
    assert not any("kappa_curve" in part for part in cmd)


def test_post_eval_ranked_default_is_ten_rows_per_page():
    root = Path(__file__).resolve().parents[1]
    post_eval_source = (root / "post_eval.py").read_text(encoding="utf-8")
    parent_source = (root / "post_eval_parent.py").read_text(encoding="utf-8")
    assert 'ap.add_argument("--n_panel", type=int, default=10' in post_eval_source
    assert 'ap.add_argument("--n_panel", type=int, default=10)' in parent_source
