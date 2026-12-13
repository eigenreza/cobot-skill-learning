"""Command-line tasks for reproducible experiments."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(prog="cobot")
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("hygiene")
    audit.add_argument("--root", type=Path, default=Path.cwd())
    audit.add_argument("--key-file", type=Path)
    audit.add_argument("--exclude-file", type=Path, action="append", default=[])
    audit.add_argument("--report", type=Path)
    data = sub.add_parser("data")
    data.add_argument("task", choices=["push", "insert"])
    data.add_argument("--count", type=int, default=200)
    data.add_argument("--images", action="store_true")
    data.add_argument("--split", choices=["data", "validation"], default="data")
    data.add_argument("--root", type=Path, default=Path("data/raw"))
    convert = sub.add_parser("convert-data")
    convert.add_argument("task", choices=["push", "insert"])
    convert.add_argument("--root", type=Path, default=Path("data/raw"))
    convert.add_argument("--destination", type=Path, default=Path("data/work"))
    train = sub.add_parser("train")
    train.add_argument("task", choices=["push", "insert"])
    train.add_argument("family", choices=["bc", "act", "flow", "diffusion"])
    train.add_argument("--count", type=int, default=50)
    train.add_argument("--seed", type=int, default=401)
    train.add_argument("--steps", type=int, default=10000)
    train.add_argument("--device", default="cpu")
    train.add_argument("--output", type=Path)
    train.add_argument("--root", type=Path, default=Path("data/raw"))
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--horizon", type=int, default=8)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("checkpoint", type=Path)
    evaluate.add_argument("--split", choices=["validation", "evaluation", "calibration"], default="validation")
    evaluate.add_argument("--episodes", type=int, default=20)
    evaluate.add_argument("--steps", type=int, default=8)
    evaluate.add_argument("--solver", choices=["euler", "heun", "multistep"], default="euler")
    evaluate.add_argument("--execute", type=int, default=4)
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--record", action="store_true")
    evaluate.add_argument("--scheme", choices=["wait", "switch", "ensemble", "rtc"])
    evaluate.add_argument("--delay-ms", type=float, default=0)
    export = sub.add_parser("export")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--steps", type=int, default=8)
    export.add_argument("--solver", choices=["euler", "heun", "multistep"], default="euler")
    export.add_argument("--realtime", action="store_true")
    calibration = sub.add_parser("calibrate")
    calibration.add_argument("checkpoint", type=Path)
    calibration.add_argument("output", type=Path)
    calibration.add_argument("--episodes", type=int, default=200)
    calibration.add_argument("--split", choices=["calibration", "validation"], default="calibration")
    calibration.add_argument("--alpha", type=float, default=0.05)
    calibration.add_argument("--window", type=int, default=5)
    calibration.add_argument("--rule", choices=["both", "either"], default="both")
    calibration.add_argument("--offset", type=int, default=0)
    monitor_export = sub.add_parser("export-monitor")
    monitor_export.add_argument("checkpoint", type=Path)
    monitor_export.add_argument("calibration", type=Path)
    monitor_export.add_argument("output", type=Path)
    features = sub.add_parser("image-features")
    features.add_argument("--count", type=int, default=200)
    features.add_argument("--device", default="cuda")
    refine = sub.add_parser("refine-images")
    refine.add_argument("checkpoint", type=Path)
    refine.add_argument("output", type=Path)
    refine.add_argument("--steps", type=int, default=2000)
    refine.add_argument("--device", default="cuda")
    refine.add_argument("--frozen", action="store_true")
    refine.add_argument("--augmentation", action="store_true")
    refine.add_argument("--encoder-learning-rate", type=float, default=.00001)
    matrix = sub.add_parser("train-matrix")
    matrix.add_argument("--config", type=Path, default=Path("configs/training_matrix.json"))
    matrix.add_argument("--max-hours", type=float, default=10)
    camera_train = sub.add_parser("train-camera")
    camera_train.add_argument("output", type=Path)
    camera_train.add_argument("config", type=Path)
    camera_train.add_argument("--seed", type=int, default=401)
    camera_train.add_argument("--device", default="cuda")
    camera_train.add_argument("--max-steps", type=int)
    camera_eval = sub.add_parser("evaluate-camera")
    camera_eval.add_argument("checkpoint", type=Path)
    camera_eval.add_argument("output", type=Path)
    camera_eval.add_argument("--split", choices=["validation", "evaluation"], default="validation")
    camera_eval.add_argument("--episodes", type=int, default=30)
    camera_eval.add_argument("--shift", type=float, default=0.)
    camera_eval.add_argument("--device", default="cpu")
    path_results = sub.add_parser("collect-path-results")
    path_results.add_argument("folder", type=Path)
    extension_report = sub.add_parser("report-extensions")
    extension_report.add_argument("--check", action="store_true")
    integer_calibration = sub.add_parser("calibrate-integer")
    integer_calibration.add_argument("checkpoint", type=Path)
    integer_calibration.add_argument("output", type=Path)
    integer_calibration.add_argument("--samples", type=int, default=1024)
    integer_refinement = sub.add_parser("refine-integer")
    integer_refinement.add_argument("checkpoint", type=Path)
    integer_refinement.add_argument("calibration", type=Path)
    integer_refinement.add_argument("output", type=Path)
    integer_refinement.add_argument("--device", default="cpu")
    integer_eval = sub.add_parser("evaluate-integer")
    integer_eval.add_argument("model", type=Path)
    integer_eval.add_argument("metadata", type=Path)
    integer_eval.add_argument("output", type=Path)
    integer_eval.add_argument("--split", choices=["validation", "evaluation"], default="validation")
    integer_eval.add_argument("--episodes", type=int, default=30)
    noisy_data = sub.add_parser("noisy-data")
    noisy_data.add_argument("noise_std", type=float)
    noisy_data.add_argument("--count", type=int, default=200)
    noisy_data.add_argument("--root", type=Path, default=Path("data/noisy"))
    noise_train = sub.add_parser("practice-noise")
    noise_train.add_argument("checkpoint", type=Path)
    noise_train.add_argument("output", type=Path)
    noise_train.add_argument("--config", type=Path, default=Path("configs/noise_practice.json"))
    noise_train.add_argument("--episodes", type=int, default=2000)
    noise_eval = sub.add_parser("evaluate-noise")
    noise_eval.add_argument("checkpoint", type=Path)
    noise_eval.add_argument("output", type=Path)
    noise_eval.add_argument("--split", choices=["validation", "evaluation"], default="validation")
    noise_eval.add_argument("--episodes", type=int, default=30)
    noise_eval.add_argument("--record", action="store_true")
    path_eval = sub.add_parser("evaluate-path-safety")
    path_eval.add_argument("checkpoint", type=Path)
    path_eval.add_argument("output", type=Path)
    path_eval.add_argument("--mode", choices=["none", "classic", "barrier", "path"], default="path")
    path_eval.add_argument("--split", choices=["validation", "evaluation"], default="evaluation")
    path_eval.add_argument("--episodes", type=int, default=100)
    path_eval.add_argument("--prediction-seconds", type=float, default=.5)
    path_eval.add_argument("--stop-seconds", type=float, default=.25)
    path_eval.add_argument("--record", action="store_true")
    safety_eval = sub.add_parser("evaluate-safety")
    safety_eval.add_argument("checkpoint", type=Path)
    safety_eval.add_argument("output", type=Path)
    safety_eval.add_argument("--mode", choices=["none","classic","barrier"], default="barrier")
    safety_eval.add_argument("--split", choices=["validation","evaluation"], default="evaluation")
    safety_eval.add_argument("--episodes", type=int, default=100)
    safety_eval.add_argument("--record", action="store_true")
    safety_eval.add_argument("--prediction-seconds", type=float, default=.5)
    eval_matrix = sub.add_parser("evaluate-matrix")
    eval_matrix.add_argument("--config", type=Path, default=Path("configs/training_matrix.json"))
    eval_matrix.add_argument("--workers", type=int, default=2)
    eval_matrix.add_argument("--max-hours", type=float, default=16)
    student = sub.add_parser("distill")
    student.add_argument("checkpoint", type=Path)
    student.add_argument("output", type=Path)
    student.add_argument("--steps", type=int, default=10000)
    student.add_argument("--device", default="cpu")
    student.add_argument("--pairs", type=int, default=16384)
    student.add_argument("--bc-weight", type=float, default=0.)
    practice_parser=sub.add_parser("practice")
    practice_parser.add_argument("checkpoint",type=Path)
    practice_parser.add_argument("output",type=Path)
    practice_parser.add_argument("--episodes",type=int,default=200)
    practice_parser.add_argument("--device",default="cpu")
    practice_parser.add_argument("--mass",type=float,default=1.)
    practice_parser.add_argument("--first-seed",type=int,default=40000)
    practice_parser.add_argument("--strength",type=float,default=.25)
    practice_parser.add_argument("--learning-rate",type=float,default=.0003)
    practice_parser.add_argument("--residual-penalty",type=float,default=0.)
    helper_parser=sub.add_parser("help-seeking")
    helper_parser.add_argument("checkpoint",type=Path)
    helper_parser.add_argument("calibration",type=Path)
    helper_parser.add_argument("output",type=Path)
    helper_parser.add_argument("--episodes",type=int,default=200)
    helper_parser.add_argument("--device",default="cpu")
    helper_parser.add_argument("--first-seed",type=int,default=40000)
    study_parser=sub.add_parser("studies")
    study_parser.add_argument("config",type=Path)
    study_parser.add_argument("--workers",type=int,default=2)
    study_parser.add_argument("--max-hours",type=float,default=30)
    study_parser.add_argument("--validation-only",action="store_true")
    derived=sub.add_parser("evaluate-derived")
    derived.add_argument("--config",type=Path,default=Path("configs/derived_matrix.json"))
    derived.add_argument("--workers",type=int,default=1)
    derived.add_argument("--max-hours",type=float,default=30)
    extra_train=sub.add_parser("train-studies")
    extra_train.add_argument("--max-hours",type=float,default=12)
    deploy_check=sub.add_parser("deployment-check")
    deploy_check.add_argument("checkpoint",type=Path)
    deploy_check.add_argument("folder",type=Path)
    deploy_check.add_argument("--timing",action="store_true")
    deploy_check.add_argument("--executable",type=Path)
    diversity=sub.add_parser("mode-coverage")
    diversity.add_argument("checkpoint",type=Path)
    diversity.add_argument("output",type=Path)
    diversity.add_argument("--steps",type=int,default=8)
    signed=sub.add_parser("verify-audit")
    signed.add_argument("--root",type=Path,default=Path.cwd())
    signed.add_argument("--exclude-file",type=Path,action="append",default=[])
    attest_parser=sub.add_parser("attest")
    attest_parser.add_argument("--key-file",type=Path,required=True)
    attest_parser.add_argument("--signing-key",type=Path,required=True)
    attest_parser.add_argument("--reviewed-warnings",action="store_true")
    attest_parser.add_argument("--exclude-file",type=Path,action="append",default=[])
    recording = sub.add_parser("record")
    recording.add_argument("checkpoint",type=Path)
    recording.add_argument("output",type=Path)
    recording.add_argument("--seed",type=int,default=30000)
    recording.add_argument("--kind",choices=["policy","safety","monitor"],default="policy")
    recording.add_argument("--mode",choices=["none","classic","barrier"],default="barrier")
    recording.add_argument("--calibration",type=Path)
    recording.add_argument("--scheme",choices=["wait","switch","ensemble","rtc"])
    recording.add_argument("--delay-ms",type=float,default=0)
    sampler_time = sub.add_parser("time-solvers")
    sampler_time.add_argument("checkpoint",type=Path)
    sampler_time.add_argument("output",type=Path)
    sampler_time.add_argument("--calls",type=int,default=1000)
    sampler_time.add_argument("--load",default="idle")
    timing_report = sub.add_parser("timing-report")
    timing_report.add_argument("--check", action="store_true")
    sub.add_parser("collect-timing")
    sub.add_parser("collect-browser-parity")
    sub.add_parser("calibrate-studies")
    sub.add_parser("training-records")
    record_audit = sub.add_parser("audit-records")
    record_audit.add_argument("--complete", action="store_true")
    sub.add_parser("site-models")
    sub.add_parser("policy-fixtures")
    sub.add_parser("posters")
    asset_check = sub.add_parser("check-assets")
    asset_check.add_argument("--complete", action="store_true")
    figure_parser = sub.add_parser("figures")
    figure_parser.add_argument("--check", action="store_true")
    sub.add_parser("export-browser")
    noisy_live = sub.add_parser("stage-noisy-live")
    noisy_live.add_argument("folder", type=Path)
    sub.add_parser("collect-results")
    study = sub.add_parser("study")
    study.add_argument("name", choices=["safety", "noise", "noisy", "camera", "integer"])
    study.add_argument("--folder", type=Path)
    study.add_argument("--workers", type=int, default=3)
    study.add_argument("--device", default="cpu")
    noise_export = sub.add_parser("export-noise-actor")
    noise_export.add_argument("checkpoint", type=Path)
    noise_export.add_argument("output", type=Path)
    extension_record = sub.add_parser("record-extension")
    extension_record.add_argument("kind", choices=["path", "camera", "noise"])
    extension_record.add_argument("checkpoint", type=Path)
    extension_record.add_argument("output", type=Path)
    extension_record.add_argument("--seed", type=int, default=30000)
    extension_record.add_argument("--source-record", type=Path)
    extension_collect = sub.add_parser("collect-extension")
    extension_collect.add_argument("study", choices=["noise", "noisy", "camera", "integer"])
    extension_collect.add_argument("folder", type=Path)
    report=sub.add_parser("report")
    report.add_argument("--check",action="store_true")
    sub.add_parser("safety-fixtures")
    sub.add_parser("browser-fixtures")
    sub.add_parser("test")
    sub.add_parser("verify-splits")
    args = parser.parse_args()
    if args.command == "data":
        from .datasets import generate
        generate(args.task, args.count, args.images, args.root, args.split)
        return 0
    if args.command == "convert-data":
        from .datasets import export_lerobot
        export_lerobot(args.task, args.root, args.destination)
        return 0
    if args.command == "train":
        from .training import train
        train(args.task, args.family, args.count, args.seed, args.steps,
              args.device, args.output, args.root, args.batch_size, args.horizon)
        return 0
    if args.command == "evaluate":
        from .evaluation import evaluate
        evaluate(args.checkpoint, args.split, args.episodes, args.steps, args.solver,
                 args.execute, args.output, args.record, args.scheme, args.delay_ms)
        return 0
    if args.command == "export":
        from .export import export_checkpoint, export_realtime
        if args.realtime:
            export_realtime(args.checkpoint,args.output,args.steps)
        else:
            export_checkpoint(args.checkpoint,args.output,args.steps,args.solver)
        return 0
    if args.command == "calibrate":
        from .monitoring import calibrate
        calibrate(args.checkpoint,args.output,args.episodes,args.alpha,args.split,args.window,args.rule,args.offset)
        return 0
    if args.command == "export-monitor":
        from .monitoring import export_monitor
        export_monitor(args.checkpoint,args.calibration,args.output)
        return 0
    if args.command == "image-features":
        from .vision import prepare_features
        print(json.dumps(prepare_features(args.count, args.device), indent=2))
        return 0
    if args.command == "refine-images":
        from .vision_training import refine_images
        refine_images(args.checkpoint, args.output, args.steps, args.device, not args.frozen, augmentation=args.augmentation, encoder_learning_rate=args.encoder_learning_rate)
        return 0
    if args.command == "train-matrix":
        from .experiments import train_matrix
        train_matrix(args.config, args.max_hours)
        return 0
    if args.command == "train-camera":
        from .camera_training import train_camera
        train_camera(args.output, args.config, args.seed, args.device, args.max_steps)
        return 0
    if args.command == "evaluate-camera":
        from .camera_training import evaluate_camera
        evaluate_camera(args.checkpoint, args.output, args.split, args.episodes, args.shift, args.device)
        return 0
    if args.command == "record-extension":
        from .extension_recording import record_extension
        record_extension(args.kind, args.checkpoint, args.output, args.seed, args.source_record)
        return 0
    if args.command == "export-noise-actor":
        from .noise_export import export_noise_actor
        print(json.dumps(export_noise_actor(args.checkpoint, args.output)))
        return 0
    if args.command == "study":
        import importlib
        module = importlib.import_module(".study_" + args.name, __package__)
        module.execute(args.folder, args.workers, args.device)
        return 0
    if args.command == "collect-extension":
        from .extension_collect import collect_noise_study, collect_noisy_study, collect_camera_study, collect_integer_study
        functions = {"noise": collect_noise_study, "noisy": collect_noisy_study, "camera": collect_camera_study, "integer": collect_integer_study}
        print(json.dumps(functions[args.study](args.folder)))
        return 0
    if args.command == "collect-path-results":
        from .extension_reporting import collect_path_study
        print(json.dumps(collect_path_study(args.folder)))
        return 0
    if args.command == "report-extensions":
        from .extension_reporting import render_extensions
        render_extensions(check=args.check)
        return 0
    if args.command == "calibrate-integer":
        from .integer_study import calibrate_integer
        calibrate_integer(args.checkpoint, args.output, args.samples)
        return 0
    if args.command == "refine-integer":
        from .integer_study import refine_integer
        refine_integer(args.checkpoint, args.calibration, args.output, device=args.device)
        return 0
    if args.command == "evaluate-integer":
        from .integer_study import evaluate_integer
        evaluate_integer(args.model, args.metadata, args.output, args.split, args.episodes)
        return 0
    if args.command == "noisy-data":
        from .noisy_experts import generate_noisy_experts
        generate_noisy_experts(args.noise_std, args.count, args.root)
        return 0
    if args.command == "practice-noise":
        from .noise_practice import noise_practice
        noise_practice(args.checkpoint, args.output, args.config, args.episodes)
        return 0
    if args.command == "evaluate-noise":
        from .noise_practice import evaluate_noise_practice
        evaluate_noise_practice(args.checkpoint, args.output, args.split, args.episodes, args.record)
        return 0
    if args.command == "evaluate-path-safety":
        from .path_safety import evaluate_path_safety
        evaluate_path_safety(args.checkpoint, args.output, args.mode, args.split, args.episodes,
                             args.prediction_seconds, args.stop_seconds, record=args.record)
        return 0
    if args.command == "evaluate-safety":
        from .safety_evaluation import evaluate_safety
        evaluate_safety(args.checkpoint,args.output,args.mode,args.split,args.episodes,args.record,args.prediction_seconds)
        return 0
    if args.command == "evaluate-matrix":
        from .experiments import evaluate_matrix
        evaluate_matrix(args.config,args.workers,args.max_hours)
        return 0
    if args.command == "distill":
        from .distillation import distill
        distill(args.checkpoint,args.output,args.steps,args.device,args.pairs,bc_weight=args.bc_weight)
        return 0
    if args.command == "practice":
        from .practice import practice
        change={"mass_multiplier":args.mass} if args.mass!=1 else None
        practice(args.checkpoint,args.output,args.episodes,args.device,change,args.first_seed,args.strength,args.learning_rate,args.residual_penalty)
        return 0
    if args.command == "help-seeking":
        from .help_seeking import help_seeking
        help_seeking(args.checkpoint,args.calibration,args.output,args.episodes,args.device,args.first_seed)
        return 0
    if args.command == "studies":
        from .studies import run_studies, atomic_json
        configuration = args.config
        if args.validation_only:
            conditions = [item for item in json.loads(configuration.read_text(encoding="utf-8"))["conditions"]
                          if item["kind"] == "validation"]
            if not conditions:
                raise ValueError("The study plan contains no validation conditions.")
            configuration = Path("runs/teacher-validation-plan.json")
            atomic_json(configuration, {"conditions":conditions})
        run_studies(configuration,args.workers,args.max_hours)
        return 0
    if args.command == "evaluate-derived":
        from .derived_studies import run_derived
        run_derived(args.config,args.workers,args.max_hours)
        return 0
    if args.command == "calibrate-studies":
        from .supplementary_training import calibrate_studies
        print(json.dumps(calibrate_studies()))
        return 0
    if args.command == "train-studies":
        from .supplementary_training import run_supplementary_training
        run_supplementary_training(args.max_hours)
        return 0
    if args.command == "deployment-check":
        from .deployment import check_deployment
        check_deployment(args.checkpoint,args.folder,args.timing,args.executable)
        return 0
    if args.command == "mode-coverage":
        from .mode_coverage import measure_modes
        measure_modes(args.checkpoint,args.output,args.steps)
        return 0
    if args.command == "verify-audit":
        from .attestation import verify_attestation
        print(json.dumps(verify_attestation(args.root,args.exclude_file)))
        return 0
    if args.command == "attest":
        from .attestation import attest
        print(json.dumps(attest(Path.cwd(),args.key_file,args.signing_key,args.exclude_file,args.reviewed_warnings)))
        return 0
    if args.command == "record":
        from .recording import record_episode
        record_episode(args.checkpoint,args.output,args.seed,args.kind,args.mode,args.calibration,args.scheme,args.delay_ms)
        return 0
    if args.command == "time-solvers":
        from .latency import time_solvers
        time_solvers(args.checkpoint,args.output,args.calls,args.load)
        return 0
    if args.command == "stage-noisy-live":
        from .noisy_promotion import stage_noisy_live
        print(json.dumps(stage_noisy_live(args.folder)))
        return 0
    if args.command == "export-browser":
        from .site_assets import export_browser_models
        export_browser_models()
        return 0
    if args.command == "figures":
        from .figures import generate_figures, check_figures
        check_figures() if args.check else generate_figures()
        return 0
    if args.command == "policy-fixtures":
        from .site_assets import write_policy_fixtures
        write_policy_fixtures()
        return 0
    if args.command == "posters":
        from .site_assets import write_posters
        write_posters()
        return 0
    if args.command == "check-assets":
        from .site_assets import check_site_assets
        print(json.dumps(check_site_assets(args.complete)))
        return 0
    if args.command == "site-models":
        from .site_assets import model_manifest
        model_manifest()
        return 0
    if args.command == "collect-browser-parity":
        from .site_assets import collect_browser_parity
        print(json.dumps(collect_browser_parity()))
        return 0
    if args.command == "collect-timing":
        from .latency import export_timing_results
        export_timing_results()
        return 0
    if args.command == "timing-report":
        from .latency import render_timing_results
        result = render_timing_results(check=args.check)
        print(json.dumps({"timing_rows": len(result["rows"])}))
        return 0
    if args.command == "audit-records":
        from .reproducibility import audit_records
        from .extension_reporting import audit_extensions
        print(json.dumps({"original": audit_records(complete=args.complete), "additional": audit_extensions(complete=args.complete)}))
        return 0
    if args.command == "training-records":
        from .reporting import collect_training_records
        print(json.dumps(collect_training_records()))
        return 0
    if args.command == "collect-results":
        from .reporting import collect_results
        print(json.dumps(collect_results()))
        return 0
    if args.command == "report":
        from .reporting import render_report
        print(json.dumps(render_report(check=args.check)))
        return 0
    if args.command == "safety-fixtures":
        from .safety_fixtures import write_safety_fixtures
        write_safety_fixtures()
        return 0
    if args.command == "browser-fixtures":
        from .fixtures import write_fixtures
        write_fixtures()
        return 0
    if args.command == "test":
        return subprocess.call([sys.executable, "-m", "pytest", "-q"])
    if args.command == "verify-splits":
        from .reproducibility import verify_splits
        verify_splits(Path("configs"))
        print("Frozen splits and perturbations verified.")
        return 0
    from .hygiene import scan
    report = scan(args.root, args.key_file, args.exclude_file)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for item in report["findings"]:
        print(f"{item['severity']}: {item['file']}:{item['line']}: {item['rule']}")
    print(f"Scanned {report['file_count']} files; {report['errors']} errors; {report['warnings']} warnings.")
    return 1 if report["errors"] else 0
