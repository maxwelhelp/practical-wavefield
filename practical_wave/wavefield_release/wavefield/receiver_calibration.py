"""Select and evaluate local attenuation without using test condition scores."""

import argparse
import json
from pathlib import Path

import torch

from .phase_benchmark import (
    CONDITIONS,
    DELAY_GRID,
    benchmark_time,
    evaluate,
    generator,
    trials,
)
from .receiver import AdaptiveReceiver, Correlation, WaveReceiver, load_receiver
from .receiver_cuda import CudaReceiver


def run(args):
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("select a CUDA device")
    torch.cuda.set_device(device)
    rows = {}
    for name, delays in DELAY_GRID.items():
        field = WaveReceiver(delays).to(device)
        reference = field.freeze()
        grid = torch.as_tensor(delays, device=device)
        validation = [
            trials(
                generator(device, 20771),
                device,
                grid,
                args.test_cases,
                name,
                snr,
                nuisance,
            )
            for snr, nuisance in (
                (10, "ordinary"),
                (0, "ordinary"),
                (-5, "ordinary"),
                (0, "sweep_jam"),
                (-5, "sweep_jam"),
            )
        ]
        candidates = {}
        for threshold in (1.2, 1.5, 2.0):
            for strength in (0.0, 1.0, 3.0, 6.0):
                model = AdaptiveReceiver(reference, threshold, strength)
                quality = [
                    evaluate(model, data, grid, args.batch)["accuracy"]
                    for data in validation
                ]
                candidates[threshold, strength] = sum(quality) / len(quality)
        selected = max(candidates, key=candidates.get)
        print(name, selected, candidates[selected], flush=True)
        adaptive = AdaptiveReceiver(reference, *selected)
        torch.save(
            dict(
                delays=delays,
                weights=field.state_dict(),
                attenuation=dict(threshold=selected[0], strength=selected[1]),
            ),
            args.checkpoints / f"{name}_adaptive.pt",
        )
        trained = load_receiver(args.checkpoints / f"{name}_17.pt", device)
        data = {
            key: trials(
                generator(device, 90483),
                device,
                grid,
                args.test_cases,
                name,
                snr,
                nuisance,
            )
            for key, (snr, nuisance) in (
                CONDITIONS
                | {"third_jam0": (0, "edge_jam"), "random_jam0": (0, "sweep_jam")}
            ).items()
        }
        models = {
            "adaptive": adaptive,
            "fixed_phase": reference,
            "trained_phase": trained,
            "gcc": Correlation(delays, phat=False).to(device),
            "gcc_phat": Correlation(delays, phat=True).to(device),
        }
        maximum_error = {}
        if args.fused:
            for key in ("adaptive", "fixed_phase", "trained_phase", "gcc", "gcc_phat"):
                fast = CudaReceiver(models[key])
                errors = []
                with torch.no_grad():
                    for case in ("0db", "random_jam0", "drift0"):
                        x = data[case][0]
                        expected = models[key](x)
                        observed = fast(x)
                        torch.testing.assert_close(
                            observed, expected, atol=1e-5, rtol=3e-6
                        )
                        errors.append(float((expected - observed).abs().max()))
                maximum_error[key] = max(errors)
                models[key + "_cuda"] = fast
        rows[name] = dict(
            selected=dict(threshold=selected[0], strength=selected[1]),
            max_fused_score_error=maximum_error,
            validation=[(t, s, acc) for (t, s), acc in candidates.items()],
            outcomes={
                key: {
                    case: evaluate(model, x, grid, args.batch)
                    for case, x in data.items()
                }
                for key, model in models.items()
            },
            timing={
                key: {
                    batch: benchmark_time(model, data["0db"][0][:batch])
                    for batch in (1, args.batch)
                }
                for key, model in models.items()
            },
        )
    return dict(
        tasks=rows,
        device=torch.cuda.get_device_name(device),
        test_cases=args.test_cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--test-cases", type=int, default=1536)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--checkpoints", type=Path, default=Path("results/receiver"))
    parser.add_argument("--fused", action="store_true")
    args = parser.parse_args()
    if args.batch < 1 or args.test_cases < max(args.batch, 2):
        parser.error("test-cases must cover a batch")
    result = run(args)
    (args.checkpoints / "calibration.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
