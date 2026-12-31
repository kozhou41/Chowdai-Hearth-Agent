"""Serve an AutoStone checkpoint and relay the advisor worker's JSON lines."""

import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from threading import Event, Thread


def resolve_dotnet():
    binary = "dotnet.exe" if sys.platform == "win32" else "dotnet"
    candidates = [
        Path.home() / ".dotnet" / binary,
        Path("/usr/local/share/dotnet/dotnet"),
        Path("/opt/homebrew/bin/dotnet"),
    ]
    if root := os.environ.get("DOTNET_ROOT"):
        candidates.insert(0, Path(root) / binary)
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    if found := shutil.which("dotnet"):
        return found
    raise FileNotFoundError("dotnet not found. Set DOTNET_ROOT or install dotnet.")


def choose_device(requested, torch):
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        try:
            torch.ones(1, device="mps").add_(1)
            torch.mps.synchronize()
            return "mps"
        except (RuntimeError, NotImplementedError):
            pass
    return "cpu"


def enable_windows_child_cleanup():
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
            ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
            ("max_working_set", ctypes.c_size_t), ("active_process_limit", wintypes.DWORD),
            ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
            ("scheduling", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("basic", BasicLimits), ("io_counters", ctypes.c_uint64 * 6),
            ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
            ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t),
        ]

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    api.CreateJobObjectW.restype = wintypes.HANDLE
    api.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    api.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    api.GetCurrentProcess.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    job = api.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (not api.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            or not api.AssignProcessToJobObject(job, api.GetCurrentProcess())):
        error = ctypes.get_last_error()
        api.CloseHandle(job)
        raise ctypes.WinError(error)
    # The OS closes this non-inheritable handle on bridge exit. Joining before
    # Popen puts the child in the job from creation, including on TerminateProcess.


def relay(command, cwd, stop, port):
    with subprocess.Popen(command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
        def forward_requests():
            try:
                with child.stdin:
                    # Avoid a buffered read on sys.stdin in a daemon thread during interpreter shutdown.
                    while data := os.read(sys.stdin.fileno(), 65536):
                        child.stdin.write(data)
                        child.stdin.flush()
            except (OSError, ValueError):
                pass

        def forward_output(source, destination):
            try:
                while data := source.read1(65536):
                    destination.write(data)
                    destination.flush()
            except (OSError, ValueError):
                stop.set()

        readers = [
            Thread(target=forward_output, args=(child.stdout, sys.stdout.buffer), daemon=True),
            Thread(target=forward_output, args=(child.stderr, sys.stderr.buffer), daemon=True),
        ]
        try:
            print(f"AutoStone bridge port={port} worker_pid={child.pid}", file=sys.stderr, flush=True)
            for reader in readers:
                reader.start()
            Thread(target=forward_requests, daemon=True).start()
            while child.poll() is None and not stop.wait(0.05):
                pass
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            for reader in readers:
                if reader.ident is not None:
                    reader.join()
        return 0 if stop.is_set() else child.returncode


def add_mixed_options(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--v62", action="store_true", help="Serve a V62 checkpoint or ensemble")
    mode.add_argument("--v7", action="store_true", help="Serve the frozen S8 V62 + AutoStoneNet ensemble")
    mode.add_argument("--v71", "--v7.1", action="store_true", help="Serve the frozen v7.1 ensemble")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--raw-heads", type=int)
    for option in ("policy-ensemble", "policy-weights", "value-ensemble", "value-weights",
                   "value-mask-modes", "mulligan-ckpt", "aux-autonet-ckpt", "aux-autonet-policy-ckpt"):
        parser.add_argument(f"--v62-{option}", dest=f"v62_{option.replace('-', '_')}0")
    for bucket in ("sot", "turn0"):
        parser.add_argument(f"--v62-aux-autonet-{bucket}-ckpt", dest=f"v62_aux_autonet_{bucket}_ckpt0")
        parser.add_argument(f"--v62-aux-autonet-{bucket}-alpha", dest=f"v62_aux_autonet_{bucket}_alpha0", type=float)
    parser.add_argument("--v62-aux-autonet-alpha", dest="v62_aux_autonet_alpha0", type=float, default=0.5)
    parser.add_argument("--v62-aux-autonet-policy-alpha", dest="v62_aux_autonet_policy_alpha0", type=float, default=0.0)
    parser.add_argument("--v62-aux-autonet-turn0", dest="v62_aux_autonet_turn00",
                        action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--v62-eot-only-value", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--v62-eot-mask-mode", dest="v62_eot_mask_mode0",
                        choices=("legacy", "keep_curr_turn", "none"), default="legacy")
    parser.add_argument("--policy-logit-scale", dest="policy_logit_scale0", type=float, default=1.0)
    parser.set_defaults(max_batch=None)


def main(argv=None):
    exp_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--decks", type=Path, default=exp_dir / "standard-decks-v3722.json")
    parser.add_argument("--label", default="HearthPilot")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--rollout-k", type=int)
    parser.add_argument("--gumbel-m", type=int)
    parser.add_argument("--lethal-k", type=int, default=64)
    parser.add_argument("--q-agg", default="world2max")
    parser.add_argument("--eot-eval")
    parser.add_argument("--q-norm", default="minmax")
    parser.add_argument("--delta-v-beta", type=float, default=0.0)
    parser.add_argument("--lethal-ms", type=int, default=15)
    parser.add_argument("--mull-draws", type=int)
    parser.add_argument("--two-layer", type=int, default=None)
    parser.add_argument("--root-dedupe-pos", type=int, default=None)
    parser.add_argument("--anti-optimism", type=int, default=None)
    parser.add_argument("--exact-lethal", type=int, default=None)
    parser.add_argument("--ev-prior-lambda", type=float, default=None,
                        help="Weight of the policy prior in EV search.")
    parser.add_argument("--ev-rerank-top", type=int, default=None)
    parser.add_argument("--ev-worlds", type=int, default=None)
    parser.add_argument("--ev-rerank-rollout", type=int, choices=(0, 1), default=None)
    parser.add_argument("--end-turn-completion", type=int, choices=(0, 1), default=None)
    for key in ("ev-max-per-root", "reply-top", "trunc-plies", "trunc-worlds", "trunc-rollout-k", "trunc-lethal-k"):
        parser.add_argument("--" + key, type=int)
    for key in ("ev-keep-policy-top", "ev-fresh-worlds"):
        parser.add_argument("--" + key, type=int, choices=(0, 1))
    for key in ("reply-blend", "reply-beta", "trunc-margin", "trunc-temp"):
        parser.add_argument("--" + key, type=float)
    parser.add_argument("--reply-mode", choices=("none", "ev_reply_crn", "ev_reply_own_sot", "trunc_crn", "neural"))
    parser.add_argument("--deck-plans", type=str, default="")
    add_mixed_options(parser)
    args = parser.parse_args(argv)
    defaults = dict(rollout_k=16, gumbel_m=8, mull_draws=16)
    if args.v7 or args.v71:
        if args.ckpt is not None:
            parser.error("Frozen presets select their own checkpoints; omit --ckpt")
        from v62 import v7_manifest as manifest

        baseline = manifest.V71_BASELINE if args.v71 else manifest.V7_BASELINE
        if args.v71:
            defaults.update(baseline["live_advisor_defaults"])

        try:
            args.ckpt, options = manifest.frozen_v71_slot() if args.v71 else manifest.frozen_v7_slot()
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        vars(args).update(options)
        args.v62_eot_only_value = baseline["eot_only_value"]
    for key, default in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, default)
    # The legacy bridge defaults to AutoStone's delta head, which V62 does not have.
    args.eot_eval = args.eot_eval or ("neural" if args.v62 or args.v7 or args.v71 else "delta")
    if args.ckpt is None and not (args.v62 and args.v62_policy_ensemble0):
        parser.error("--ckpt, --v7, --v71 or a --v62 policy ensemble is required")
    ckpt = args.ckpt.resolve() if args.ckpt else None
    dll = args.worker.resolve()
    deck_plans = (exp_dir / args.deck_plans).resolve() if args.deck_plans else None
    if args.tokenizer is not None:
        args.tokenizer = args.tokenizer.resolve()
    for path in (ckpt, dll, deck_plans, args.tokenizer):
        if path is not None and not path.is_file():
            parser.error(f"file not found: {path}")
    dotnet = resolve_dotnet()
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    if sys.platform == "win32":
        enable_windows_child_cleanup()

    from autostone_gpu_server import AutoServer, InferenceWorker, torch

    device = choose_device(args.device, torch)
    if device == "cpu":
        torch.set_num_threads(1)
    bf16 = device == "cuda" if args.bf16 is None else args.bf16
    mixed = args.v62 or args.v7 or args.v71
    if mixed:
        from v62.gpu_server import MixedAutoServer, MixedWorker

        for key, spec in vars(args).copy().items():
            if key.startswith("v62_") and key.endswith(("ensemble0", "ckpt0")) and spec:
                # Resolve before launching the advisor, which uses exp/ as its cwd.
                paths = [Path(item.strip()).resolve() for item in spec.split(",")]
                for path in paths:
                    if not path.is_file():
                        parser.error(f"file not found: {path}")
                setattr(args, key, ",".join(map(str, paths)))
        args.device, args.bf16 = device, bf16
        worker = MixedWorker(args)
        server_class, server_options = MixedAutoServer, {"static_weights": True}
    else:
        worker = InferenceWorker(device, bf16, compile_model=False)
        server_class, server_options = AutoServer, {}
    try:
        if mixed:
            worker.add_v62(0, ckpt, args)
        else:
            worker.reload(0, ckpt)
        if stop.is_set():
            return 0
        with server_class(("127.0.0.1", 0), worker, **server_options) as server:
            port = server.server_address[1]
            listener = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            listener.start()
            try:
                settings = ("label", "rollout_k", "gumbel_m", "lethal_k", "q_agg", "eot_eval", "q_norm",
                            "delta_v_beta", "lethal_ms", "mull_draws")
                command = [dotnet, str(dll), "autostone-advisor-serve", f"model=gpu:127.0.0.1:{port}/0",
                           f"decks={args.decks.resolve()}", *(f"{key}={getattr(args, key)}" for key in settings)]
                optional_settings = ("two_layer", "root_dedupe_pos", "anti_optimism", "exact_lethal",
                                     "ev_prior_lambda", "ev_rerank_top", "ev_worlds", "ev_rerank_rollout", "end_turn_completion",
                                     "ev_max_per_root", "ev_keep_policy_top", "ev_fresh_worlds", "reply_mode",
                                     "trunc_plies", "trunc_worlds", "reply_top", "trunc_rollout_k", "trunc_lethal_k",
                                     "reply_blend", "reply_beta", "trunc_margin", "trunc_temp")
                for key in optional_settings:
                    value = getattr(args, key)
                    if value is not None:
                        command.append(f"{key}={value}")
                if deck_plans is not None:
                    command.append(f"deck_plans={deck_plans}")
                return relay(command, exp_dir, stop, port)
            finally:
                server.shutdown()
                listener.join()
    finally:
        worker.close()


if __name__ == "__main__":
    sys.exit(main())
