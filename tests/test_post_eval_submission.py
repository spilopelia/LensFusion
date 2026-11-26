"""Shell argument forwarding; scheduler/campaign resolver are explicit test doubles."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def test_submission_separates_evaluation_options_and_job_forwards_them(tmp_path):
    source = Path(__file__).resolve().parents[1]
    repo = tmp_path/"repo"
    folder = repo/"scripts/mock_experiment"
    folder.mkdir(parents=True)
    for name in ("submit_post_eval.sh", "_post_eval_job.sh", "workflow_common.sh"):
        shutil.copy2(source/"scripts/mock_experiment"/name, folder/name)
    (repo/"post_eval.py").write_text("# repository marker\n")
    fake = tmp_path/"bin"
    fake.mkdir()
    recorder = fake/"python"
    recorder.write_text(f"#!{sys.executable}\n"+'''import json,os,sys
from pathlib import Path
a=sys.argv[1:]
with open(os.environ['CALLS'],'a') as f:f.write(json.dumps(a)+'\\n')
if a[0].endswith('compose_mock_config.py'):
 Path(a[a.index('--output')+1]).write_text('num_images: 3\\n')
elif a[0].endswith('mock_campaign_config.py'):
 if a[a.index('--format')+1]=='shell':
  print('MOCK_CAMPAIGN_ROOT='+os.environ['CAMPAIGN'])
  print('MOCK_RESOLVED_CONFIG_SHA256=identity')
 else: print('identity')
''')
    recorder.chmod(0o755)
    sbatch = fake/"sbatch"
    sbatch.write_text(f"#!{sys.executable}\n"+'''import json,os,sys
from pathlib import Path
Path(os.environ['SBATCH_CALL']).write_text(json.dumps(sys.argv[1:]))
print('12345')
''')
    sbatch.chmod(0o755)
    (fake/"conda").write_text("#!/bin/bash\nexit 0\n")
    (fake/"conda").chmod(0o755)
    env = dict(os.environ, PATH=str(fake)+os.pathsep+os.environ["PATH"],
        MOCK_WORKFLOW_PYTHON=str(recorder), CALLS=str(tmp_path/"calls.jsonl"),
        CAMPAIGN=str(tmp_path/"campaign"), SBATCH_CALL=str(tmp_path/"sbatch.json"), SLURM_SUBMIT_DIR=str(repo))
    output = str(tmp_path/"review with spaces")
    command = ["bash", str(folder/"submit_post_eval.sh"), "num_images=3", "--coverage", "available",
               "--output-root", output, "seed=42"]
    run = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stdout+run.stderr
    calls = [json.loads(s) for s in (tmp_path/"calls.jsonl").read_text().splitlines()]
    compose = next(c for c in calls if c[0].endswith("compose_mock_config.py"))
    assert compose[compose.index("--")+1:] == ["num_images=3", "seed=42"]
    submitted = json.loads((tmp_path/"sbatch.json").read_text())
    assert submitted[0] == "--parsable"
    # Execute the real batch shell from captured argv, intercepting only its external commands.
    job = subprocess.run(["bash", *submitted[1:]], cwd=repo, env=env,
        capture_output=True, text=True, timeout=20)
    assert job.returncode == 0, job.stdout+job.stderr
    calls = [json.loads(s) for s in (tmp_path/"calls.jsonl").read_text().splitlines()]
    child = next(c for c in calls if c[0].endswith("run_post_eval.py"))
    assert child[child.index("--coverage")+1] == "available"
    assert child[child.index("--output-root")+1] == output
    assert all(c[c.index("--")+1:] == ["num_images=3", "seed=42"] for c in calls if c[0].endswith("compose_mock_config.py"))
    invalid = subprocess.run(["bash", str(folder/"submit_post_eval.sh"), "--coverage", "invalid"], cwd=repo, env=env,
        capture_output=True, text=True, timeout=20)
    assert invalid.returncode != 0


def test_parent_available_mode_always_inventories_again(tmp_path):
    from post_eval_parent import build_cmd, should_skip_run, discover_run_roots
    (tmp_path/"metrics.json").write_text("{}")
    assert not should_skip_run(tmp_path, resume=True, coverage="available")
    cmd = build_cmd(python_exe="python", eval_script=Path("post_eval.py"), run_root=tmp_path,
        device="cpu", n_panel=1, rank_jitter=0, measurement="gt", chunk=1, pattern=None,
        sample_indices_txt=None, global_filter_mode="er", hlr_filter_mode="all",
        discard_gt_hlr_below_arcsec=.15, coverage="available")
    assert cmd[cmd.index("--coverage")+1] == "available"
    inference = tmp_path/"campaign/inference/hash"
    materialized = tmp_path/"campaign/precompute/materialized"
    for path, mode in ((inference, "bundle_only"), (materialized, "mge_materialize")):
        path.mkdir(parents=True)
        (path/"chunk_plan.json").write_text(json.dumps(dict(execution_kind="ordinary_mock_sample_chunks", run_output_mode=mode)))
    child = inference/"chunk0000/bundle"
    child.mkdir(parents=True)
    (child/"bundle_unused.pth").write_text("not a separate campaign")
    assert discover_run_roots(tmp_path, coverage="available") == [inference.resolve()]


def test_existing_pointwise_wrapper_can_submit_exact_saved_root(tmp_path):
    """Real wrapper chain -> scheduler argv -> real worker -> real Python launcher."""
    source = Path(__file__).resolve().parents[1]
    repo = tmp_path/'repo'; folder = repo/'scripts/mock_experiment'
    folder.mkdir(parents=True)
    for name in ('submit_mock5000_full_mge_pointwise.sh', 'submit_mock5000.sh', 'submit_mock.sh',
                 'submit_post_eval.sh', '_post_eval_job.sh', 'workflow_common.sh', 'run_post_eval.py'):
        shutil.copy2(source/'scripts/mock_experiment'/name, folder/name)
    root = repo/'saved inference'; root.mkdir()
    (root/'chunk_plan.json').write_text('{}')
    # Stage discovery is an explicit test double, not an import fallback in the launcher.
    utils_dir = repo / 'utils'
    utils_dir.mkdir()
    (utils_dir / '__init__.py').write_text('')
    (utils_dir / 'inference_bundle.py').write_text('def planned_inference_bundles(root):\n    return []\n')
    # External evaluation kernels/bundle loading are replaced, not the launcher.
    (repo/'post_eval.py').write_text('import json,os,sys\nfrom pathlib import Path\n'
        'Path(os.environ["EVAL_CALL"]).write_text(json.dumps(sys.argv[1:]))\n')
    fake = tmp_path/'bin'; fake.mkdir()
    (fake/'python').write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    (fake/'conda').write_text('#!/bin/bash\nexit 0\n')
    (fake/'sbatch').write_text(f'#!{sys.executable}\nimport json,os,sys\nfrom pathlib import Path\n'
        'Path(os.environ["SBATCH_CALL"]).write_text(json.dumps(sys.argv[1:]))\nprint("12345")\n')
    for path in fake.iterdir(): path.chmod(0o755)
    env = dict(os.environ, PATH=str(fake)+os.pathsep+os.environ['PATH'],
               SBATCH_CALL=str(tmp_path/'submitted.json'), EVAL_CALL=str(tmp_path/'evaluation.json'),
               SLURM_SUBMIT_DIR=str(repo))
    output = tmp_path/'report with spaces'
    command = ['bash', str(folder/'submit_mock5000_full_mge_pointwise.sh'), 'post_eval',
               '--inference-root', str(root), '--coverage', 'available', '--output-root', str(output)]
    result = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    submitted = json.loads(Path(env['SBATCH_CALL']).read_text())
    assert submitted[0] == '--parsable'
    assert '--resolved-config' not in submitted and not (repo/'workflow').exists()
    result = subprocess.run(['bash', *submitted[1:]], cwd=repo, env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout+result.stderr
    child = json.loads(Path(env['EVAL_CALL']).read_text())
    assert child[child.index('--root')+1] == str(root.resolve())
    assert child[child.index('--coverage')+1] == 'available'
    assert child[child.index('--output-root')+1] == str(output)
    assert child[child.index('--chunk')+1] == '100'
    # Both refresh modes survive submit shell -> worker -> real Python dispatcher.
    qc_args = ['--publication-qc-only', '--publication-qc-config', str(tmp_path/'qc config.yaml')]
    refresh_base = ['bash', str(folder/'submit_post_eval.sh'), '--inference-root', str(root),
                    '--output-root', str(output)]
    submitted_run = subprocess.run(refresh_base+qc_args, cwd=repo, env=env,
                                   capture_output=True, text=True, timeout=15)
    assert submitted_run.returncode == 0, submitted_run.stderr
    submitted = json.loads(Path(env['SBATCH_CALL']).read_text())
    worker = subprocess.run(['bash', *submitted[1:]], cwd=repo, env=env,
                            capture_output=True, text=True, timeout=15)
    assert worker.returncode == 0, worker.stdout+worker.stderr
    child = json.loads(Path(env['EVAL_CALL']).read_text())
    assert '--publication-qc-only' in child
    assert child[child.index('--publication-qc-config')+1] == str(tmp_path/'qc config.yaml')
    replot = repo/'scripts/post_eval/replot_saved_mock_metrics.py'
    replot.parent.mkdir(parents=True)
    shutil.copy2(repo/'post_eval.py', replot)  # External plotting kernel only.
    submitted_run = subprocess.run(refresh_base+['--plots-only','--report-prefix','mock5000'],
                                   cwd=repo,env=env,capture_output=True,text=True,timeout=15)
    assert submitted_run.returncode == 0, submitted_run.stderr
    submitted = json.loads(Path(env['SBATCH_CALL']).read_text())
    worker = subprocess.run(['bash', *submitted[1:]],cwd=repo,env=env,capture_output=True,text=True,timeout=15)
    assert worker.returncode == 0, worker.stdout+worker.stderr
    child = json.loads(Path(env['EVAL_CALL']).read_text())
    assert child == ['--input-root',str(root.resolve()),'--output-root',str(output),'--report-prefix','mock5000']
    (root/'report').mkdir()
    (root/'report/mock5000_summary.json').write_text('{}')
    auto = subprocess.run(refresh_base+['--plots-only'],cwd=repo,env=env,capture_output=True,text=True,timeout=15)
    assert auto.returncode == 0, auto.stderr
    args = json.loads(Path(env['SBATCH_CALL']).read_text())
    auto = subprocess.run(['bash', *args[1:]],cwd=repo,env=env,capture_output=True,text=True,timeout=15)
    assert auto.returncode == 0, auto.stdout+auto.stderr
    child = json.loads(Path(env['EVAL_CALL']).read_text())
    assert child[child.index('--report-prefix')+1] == 'mock5000'
    for extra in (['--plots-only','--publication-qc-only'],):
        bad = subprocess.run(refresh_base+extra,cwd=repo,env=env,capture_output=True,text=True,timeout=15)
        assert bad.returncode == 0  # Submitter forwards; real dispatcher owns mode validation.
        args = json.loads(Path(env['SBATCH_CALL']).read_text())
        rejected = subprocess.run(['bash', *args[1:]],cwd=repo,env=env,capture_output=True,text=True,timeout=15)
        assert rejected.returncode != 0
    # Current Hydra/scientific contracts are never imported in exact-root mode.
    assert (repo/'utils'/'inference_bundle.py').is_file()
    for extra in (['seed=43'], ['--coverage', 'invalid'], ['--inference-root', str(root)]):
        Path(env['SBATCH_CALL']).unlink()
        bad = subprocess.run(command+extra, cwd=repo, env=env, capture_output=True, text=True, timeout=15)
        assert bad.returncode != 0, extra
        assert not Path(env['SBATCH_CALL']).exists()
        Path(env['SBATCH_CALL']).write_text('[]')
    (root/'chunk_plan.json').unlink()
    bad = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, timeout=15)
    assert bad.returncode != 0 and 'chunk_plan.json' in bad.stderr
    # The actual Python launcher also fails before launching evaluation.
    Path(env['EVAL_CALL']).unlink()
    bad = subprocess.run([sys.executable, str(folder/'run_post_eval.py'), '--inference-root', str(root)],
                         cwd=repo, env=env, capture_output=True, text=True, timeout=15)
    assert bad.returncode != 0 and not Path(env['EVAL_CALL']).exists()


def test_publication_qc_script_slurm_overrides(tmp_path):
    """Actual submit -> worker -> review script -> dispatcher; only final rendering replaced."""
    import yaml
    source = Path(__file__).resolve().parents[1]
    repo = tmp_path/'repo'; folder = repo/'scripts/post_eval'; folder.mkdir(parents=True)
    for name in ('regenerate_publication_qc.py','regenerate_publication_qc.slurm.sh','submit_publication_qc.sh'):
        shutil.copy2(source/'scripts/post_eval'/name,folder/name)
    worker = repo/'scripts/mock_experiment';worker.mkdir()
    shutil.copy2(source/'scripts/mock_experiment/run_post_eval.py',worker/'run_post_eval.py')
    config = repo/'configs/post_eval';config.mkdir(parents=True)
    shutil.copy2(source/'configs/post_eval/publication_qc.yaml',config/'publication_qc.yaml')
    # This stage substitutes the final expensive bundle/render consumer only.
    (repo/'post_eval.py').write_text('import json,os,sys,yaml\nfrom pathlib import Path\n'
        'a=sys.argv[1:]\n'
        'config=yaml.safe_load(Path(a[a.index("--publication-qc-config")+1]).read_text())\n'
        'Path(os.environ["EVAL_CALL"]).write_text(json.dumps(dict(argv=a,config=config)))\n')
    root=tmp_path/'saved inference';root.mkdir();(root/'chunk_plan.json').write_text('{}')
    report=tmp_path/'saved report';(report/'provenance').mkdir(parents=True)
    (report/'diagnostics').mkdir();(report/'diagnostics/mock_metrics.npz').touch()
    (report/'provenance/evaluation_snapshot.json').write_text(json.dumps(dict(coverage_policy='available',
        evaluation_options=dict(global_filter_mode='none',hlr_filter_mode='all',discard_gt_hlr_below_arcsec=.09))))
    fake=tmp_path/'bin';fake.mkdir()
    (fake/'python').write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    (fake/'conda').write_text('#!/bin/bash\nexit 0\n')
    (fake/'sbatch').write_text(f'#!{sys.executable}\nimport json,os,sys\nfrom pathlib import Path\n'
        'Path(os.environ["SBATCH_CALL"]).write_text(json.dumps(sys.argv[1:]))\nprint("12345")\n')
    for path in fake.iterdir():path.chmod(0o755)
    env=dict(os.environ,PATH=str(fake)+os.pathsep+os.environ['PATH'],SLURM_SUBMIT_DIR=str(repo),
             SBATCH_CALL=str(tmp_path/'submitted.json'),EVAL_CALL=str(tmp_path/'evaluated.json'))
    ranked=[10,None,None,None,None,None];categories={'7':[10,None,None]}
    arguments=['--inference-root',str(root),'--report-root',str(report),'--rank-jitter','23',
               '--rank-jitter-seed','8','--ranked-system-ids',json.dumps(ranked),
               '--category-system-ids',json.dumps(categories),'--no-show-psnr']
    result=subprocess.run(['bash',str(folder/'submit_publication_qc.sh'),*arguments],cwd=tmp_path,
                          env=env,capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stdout+result.stderr
    assert (repo/'logs').is_dir()
    submitted=json.loads(Path(env['SBATCH_CALL']).read_text())
    assert submitted[0]=='--parsable'
    result=subprocess.run(['bash',*submitted[1:]],cwd=repo,env=env,capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stdout+result.stderr
    call=json.loads(Path(env['EVAL_CALL']).read_text());settings=call['config'];argv=call['argv']
    assert settings['rank_jitter']==23 and settings['rank_jitter_seed']==8
    assert settings['ranked_system_ids']==ranked and settings['category_system_ids']==categories
    assert settings['show_psnr'] is False
    assert '--publication-qc-only' in argv
    for option,value in [('--root',str(root)),('--output-root',str(report)),('--coverage','available'),
                         ('--global_filter_mode','none'),('--discard_gt_hlr_below_arcsec','0.09')]:
        assert argv[argv.index(option)+1]==value
    Path(env['EVAL_CALL']).unlink()
    rejected=subprocess.run([sys.executable,str(folder/'regenerate_publication_qc.py'),
        '--inference-root',str(root),'--report-root',str(report),'--ranked-system-ids','not-json'],
        cwd=repo,env=env,capture_output=True,text=True,timeout=15)
    assert rejected.returncode!=0 and not Path(env['EVAL_CALL']).exists()
    result=subprocess.run([sys.executable,str(folder/'regenerate_publication_qc.py'),
        '--inference-root',str(root),'--report-root',str(report),'--show-psnr'],
        cwd=repo,env=env,capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stdout+result.stderr
    assert json.loads(Path(env['EVAL_CALL']).read_text())['config']['show_psnr'] is True


def test_seed42_full_mge_launcher_preserves_science_and_scheduler_contract(tmp_path):
    """Real stage wrappers forward one science identity; array concurrency respects 16 GPUs."""
    source = Path(__file__).resolve().parents[1]
    repo = tmp_path / "repo"
    scripts = repo / "scripts/mock_experiment"
    scripts.mkdir(parents=True)
    for name in (
        "submit_mock5000_full_mge_pointwise_resplit_seed42.sh",
        "submit_precompute.sh", "submit_inference.sh", "submit_post_eval.sh",
        "workflow_common.sh",
    ):
        shutil.copy2(source / "scripts/mock_experiment" / name, scripts / name)
    (repo / "posterior_sample_multi.py").write_text("# repository marker\n")
    fake = tmp_path / "bin"
    fake.mkdir()
    recorder = fake / "workflow_python"
    recorder.write_text(f"#!{sys.executable}\n" + '''import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ['WORKFLOW_CALLS'], 'a') as out:
    out.write(json.dumps(args)+'\\n')
if args[0].endswith('compose_mock_config.py'):
    Path(args[args.index('--output')+1]).write_text('num_images: 5000\\n')
elif args[0].endswith('mock_campaign_config.py'):
    if args[args.index('--format')+1] == 'shell':
        print('MOCK_CAMPAIGN_ROOT='+os.environ['CAMPAIGN'])
        print('MOCK_RESOLVED_CONFIG_SHA256=seed42_test')
        print('MOCK_TOTAL_IMAGES=5000')
        print('MOCK_BATCH_SIZE=100')
        print('MOCK_NUM_RUNS=10')
        print('MOCK_RUN_SHARDING=false')
        print('MOCK_MGE_CACHE_ROOT='+os.environ['CAMPAIGN']+'/mge_cache')
        print('MOCK_BASE_SEED=42')
    else: print('seed42_test')
''')
    recorder.chmod(0o755)
    sbatch = fake / "sbatch"
    sbatch.write_text(f"#!{sys.executable}\n" + '''import json,os,sys
with open(os.environ['SBATCH_CALLS'],'a') as out:
    out.write(json.dumps(sys.argv[1:])+'\\n')
print('12345')
''')
    sbatch.chmod(0o755)
    env = dict(os.environ, PATH=str(fake) + os.pathsep + os.environ["PATH"],
               MOCK_WORKFLOW_PYTHON=str(recorder),
               WORKFLOW_CALLS=str(tmp_path / "workflow.jsonl"),
               SBATCH_CALLS=str(tmp_path / "sbatch.jsonl"),
               CAMPAIGN=str(tmp_path / "campaign"))
    launcher = scripts / "submit_mock5000_full_mge_pointwise_resplit_seed42.sh"

    def run(stage, *arguments, **changes):
        runtime = dict(env, **changes)
        result = subprocess.run(["bash", str(launcher), stage, *arguments],
                                cwd=repo, env=runtime, text=True,
                                capture_output=True, timeout=15)
        return result

    assert run("precompute").returncode == 0
    submitted = [json.loads(line) for line in (tmp_path / "sbatch.jsonl").read_text().splitlines()]
    assert len(submitted) == 2  # 8 workers + dependent finalizer
    assert "--array=0-7%8" in submitted[0]
    assert any(arg.startswith("--dependency=afterok:") for arg in submitted[1])

    assert run("inference").returncode == 0
    submitted = [json.loads(line) for line in (tmp_path / "sbatch.jsonl").read_text().splitlines()]
    assert "--array=0-7%8" in submitted[-1]
    assert "--gres=gpu:2" in submitted[-1]
    assert run("recover", MOCK_MAX_CONCURRENT_JOBS="6").returncode == 0
    submitted = [json.loads(line) for line in (tmp_path / "sbatch.jsonl").read_text().splitlines()]
    assert "--array=0-7%6" in submitted[-1]
    assert "run_output.checkpoint.finalize_only=true" in submitted[-1]
    assert "run_output.checkpoint.incompatible_policy=error" in submitted[-1]
    assert run("inference", MOCK_MAX_CONCURRENT_JOBS="9").returncode != 0
    assert len((tmp_path / "sbatch.jsonl").read_text().splitlines()) == 4
    assert run("post_eval").returncode == 0

    calls = [json.loads(line) for line in (tmp_path / "workflow.jsonl").read_text().splitlines()]
    composed = [call[call.index("--")+1:] for call in calls
                if call[0].endswith("compose_mock_config.py")]
    assert len(composed) == 4
    assert composed[0] == composed[1] == composed[3]
    assert composed[2][:-2] == composed[0]
    for flags in composed:
        assert "+data=strong-lensing-resplit-seed42" in flags
        assert "+prior_models/coupled_lens=coupled_lens_scalar_resplit_seed42" in flags
        assert "+experiment/full_mge=reference" in flags
        assert "+experiment/full_mge_baseline=pointwise" in flags
        assert "+experiment/resplit_seed42=coupled_new_prior" in flags
        for index in (2, 3):
            assert f"task.operator.regularizers.image_plane.{index}.mode=pointwise_mge" in flags
            assert f"task.operator.regularizers.image_plane.{index}.baseline_empty_bin_policy=error" in flags

    # Saved-root post-eval must not silently reconstruct the current science.
    saved = tmp_path / "saved"
    saved.mkdir()
    (saved / "chunk_plan.json").write_text("{}")
    count = len((tmp_path / "workflow.jsonl").read_text().splitlines())
    result = run("post_eval", "--inference-root", str(saved), "--coverage", "available")
    assert result.returncode == 0, result.stderr
    assert len((tmp_path / "workflow.jsonl").read_text().splitlines()) == count
    submitted = [json.loads(line) for line in (tmp_path / "sbatch.jsonl").read_text().splitlines()]
    assert "--inference-root" in submitted[-1]


def test_seed42_prior_conditioning_and_curation_config_use_maintained_interfaces():
    """New labels/readers must match the real prior conditioning and curation owners."""
    import torch
    from omegaconf import OmegaConf
    from utils.prior_conditioning import build_prior_conditioning
    from utils.mock_curation import load_mock_curation_registry

    root = Path(__file__).resolve().parents[1]
    cfgs = root / "configs"
    baseline = OmegaConf.merge(
        OmegaConf.load(cfgs / "default.yaml"),
        OmegaConf.create({
            "data": OmegaConf.load(cfgs / "data/strong-lensing.yaml"),
            "prior_models": {
                "source": OmegaConf.load(cfgs / "prior_models/source/source_norm_test.yaml"),
                "coupled_lens": OmegaConf.load(cfgs / "prior_models/coupled_lens/coupled_lens_redshift_test.yaml"),
            },
            "task": OmegaConf.load(cfgs / "task/strong_lensing_source_fov_trilatent.yaml"),
        }),
        OmegaConf.load(cfgs / "experiment/mock_observation_matched_population_native_cosmos_v1.yaml"),
        OmegaConf.load(cfgs / "experiment/full_mge/reference.yaml"),
        OmegaConf.load(cfgs / "experiment/full_mge_baseline/pointwise.yaml"),
    )
    updated = OmegaConf.merge(
        baseline,
        OmegaConf.create({
            "data": OmegaConf.load(cfgs / "data/strong-lensing-resplit-seed42.yaml"),
            "prior_models": {
                "coupled_lens": OmegaConf.load(cfgs / "prior_models/coupled_lens/coupled_lens_scalar_resplit_seed42.yaml"),
            },
        }),
        OmegaConf.load(cfgs / "experiment/resplit_seed42/coupled_new_prior.yaml"),
    )
    old = OmegaConf.to_container(baseline, resolve=True)
    new = OmegaConf.to_container(updated, resolve=True)
    allowed = [
        ("data", "kappa_root"),
        ("prior_models", "coupled_lens"),
        ("mock_precompute_curation", "registry_path"),
        ("task", "prior_conditioning", "coupled_lens"),
        ("name",),
    ]
    def strip(config):
        import copy
        result = copy.deepcopy(config)
        for path in allowed:
            obj = result
            for key in path[:-1]: obj = obj[key]
            obj.pop(path[-1], None)
        return result
    assert strip(old) == strip(new)
    mc = new["prior_models"]["coupled_lens"]["model_config"]
    assert mc["num_channels"] == 128 and mc["attention_resolutions"] == 16
    assert mc["redshift_cond_dim"] == 0 and mc["scalar_cond_dim"] == 1
    assert mc["strict_model_load"] is True
    assert mc["model_path"].endswith("joint_mass_light_redshift_new_data/ema_0.9999_200000.pt")
    assert new["task"]["lens_light_reference"]["gaussians_per_basis"] == 15
    assert new["num_images"] == 5000 and new["batch_size"] == 100 and new["num_runs"] == 10
    assert new["data"]["kappa_root"].endswith("random_subhalo_resplit_seed42/test_camera_complete.h5")
    cond = build_prior_conditioning(updated, 2, "cpu", lens_redshift=torch.tensor([0.1, 0.1]))
    assert tuple(cond["coupled_lens"]["scalar_cond"].shape) == (2, 1)
    assert torch.allclose(cond["coupled_lens"]["scalar_cond"], torch.full((2, 1), .1))
    registry = load_mock_curation_registry(new["mock_precompute_curation"], repo_root=root)
    assert registry is not None
