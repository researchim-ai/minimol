"""Fixed-update data and FFN-capacity screen with function-matched initialization."""

import argparse
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
from assess_gene_context_v3 import checked_metrics, restored_rc
from train_gene_context_v3 import cuda_batch, predict_32k
from train_gene_warmup_v1 import predict

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.gene_capacity_model import GeneCapacity
from minimol.gene_context_model import GeneContext
from minimol.gene_objectives import binary_cds_loss, proper_score_key


def joint_key(scores):
    if set(scores) != {"coccidioides", "mycena"}:
        raise ValueError("both predeclared development genera required")
    return (
        float(np.mean([x["macro_f1"] for x in scores.values()])),
        -float(np.mean([x["macro_brier"] for x in scores.values()])),
    )


def save_weights(model, path):
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)


def train(config, out):
    p = json.loads(Path(config).read_text())
    for path, digest in p["code_sha256"].items():
        if sha(path) != digest:
            raise ValueError("frozen code changed")
    roots = dict(train=Path(p["train_data"]), **{k: Path(v) for k, v in p["cohorts"].items()})
    for name, root in roots.items():
        if sha(root / "report.json") != p["data_report_sha256"][name]:
            raise ValueError("frozen data report changed")
        report = json.loads((root / "report.json").read_text())
        for file, digest in report["files"].items():
            if sha(root / file) != digest:
                raise ValueError("frozen arrays changed")
    if sha(p["parent"]) != p["parent_sha256"]:
        raise ValueError("parent checkpoint changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < p["minimum_free_bytes"]:
        raise ValueError("low-memory GPU admission failed before fit")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    tick = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(p["seed"])
    model = (GeneCapacity() if p["model_variant"] == "expanded" else GeneContext()).cuda()
    state = torch.load(p["parent"], map_location="cpu", weights_only=True)
    if p["model_variant"] == "expanded":
        model.load_compact(state)
    else:
        model.load_state_dict(state)
    if sum(x.numel() for x in model.parameters()) > p["parameter_cap"]:
        raise ValueError("declared parameter cap exceeded")
    tc = np.load(roots["train"] / "train_codes.npy", mmap_mode="r")
    ty = np.load(roots["train"] / "train_labels.npy", mmap_mode="r")
    cohorts = {
        name: (
            np.load(root / "validation_codes.npy", mmap_mode="r"),
            np.load(root / "validation_labels.npy", mmap_mode="r"),
            json.loads((root / "validation_offsets.json").read_text()),
        )
        for name, root in roots.items()
        if name != "train"
    }

    def evaluate():
        values, scores = {}, {}
        for name, (c, y, offsets) in cohorts.items():
            values[name] = predict(model, c, y, offsets)
            scores[name] = checked_metrics(values[name], y, c, offsets)
        return values, scores

    def save_predictions(values, prefix):
        for name, value in values.items():
            np.savez_compressed(out / f"{prefix}_{name}.npz", probabilities=value)

    def progress(value):
        temp = out / "progress.tmp"
        temp.write_text(json.dumps(value, indent=2) + "\n")
        temp.replace(out / "progress.json")

    def timeout(*_):
        raise TimeoutError("hard300second worker limit")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(300)
    write(
        out / "started.json",
        dict(
            config_sha256=sha(config),
            started_unix=time.time(),
            device=torch.cuda.get_device_name(),
            wall_cap_seconds=p["wall_cap_seconds"],
            microbatch_by_length=p["microbatch_by_length"],
            accumulation=p["accumulation"],
        ),
    )
    try:
        values, initial = evaluate()
        for name, value in values.items():
            reference = np.load(p["parent_predictions"][name], allow_pickle=False)["probabilities"]
            if float(np.max(np.abs(value - reference))) > 1e-6:
                raise ValueError("initial frozen checkpoint replay mismatch")

        def eligible_key(scores):
            return proper_score_key(scores, initial, p["f1_tolerance"], p["brier_tolerance"])

        best, best_step = eligible_key(initial), 0
        save_weights(model, out / "best.pt")
        save_predictions(values, "best")
        optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=0.01)
        torch.manual_seed(p["seed"])
        rng = np.random.default_rng(p["seed"])
        history, steps, microsteps = [], 0, 0
        torch.cuda.reset_peak_memory_stats()
        for step in range(1, p["max_steps"] + 1):
            if time.monotonic() - tick > p["wall_cap_seconds"] - 25:
                break
            length = 16384 if step % 2 else 32768
            micro = p["microbatch_by_length"][str(length)]
            size = micro * p["accumulation"]
            indices = rng.choice(len(tc), size, replace=False)
            offsets = rng.integers(0, 98304 - length + 1, size).tolist()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group["lr"] = p["lr"] * (
                    0.1 + 0.9 * (1 + math.cos(math.pi * (step - 1) / p["max_steps"])) / 2
                )
            losses = []
            for j in range(0, size, micro):
                x, y, mask = cuda_batch(
                    tc, ty, indices[j : j + micro], offsets[j : j + micro], length, rng
                )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = binary_cds_loss(model(x), y, mask, p["dice_weight"]) / p["accumulation"]
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite loss")
                loss.backward()
                losses.append(float(loss.detach()))
                microsteps += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            steps = step
            if (
                step % p["eval_every"] == 0
                or step == p["max_steps"]
                or time.monotonic() - tick > p["wall_cap_seconds"] - 25
            ):
                values, score = evaluate()
                h = dict(
                    step=step,
                    loss=float(sum(losses)),
                    cohorts=score,
                    macro_genus_f1=joint_key(score)[0],
                    seconds=time.monotonic() - tick,
                )
                history.append(h)
                if eligible_key(score) is not None and eligible_key(score) > best:
                    best, best_step = eligible_key(score), step
                    save_weights(model, out / "best.pt")
                    save_predictions(values, "best")
                progress(h)
                print(json.dumps(h), flush=True)
        # Always preserve the final unselected model and evaluate it before loading best.
        save_weights(model, out / "last.pt")
        last_values, last_scores = evaluate()
        save_predictions(last_values, "last")
        if eligible_key(last_scores) is not None and eligible_key(last_scores) > best:
            best, best_step = eligible_key(last_scores), steps
            save_weights(model, out / "best.pt")
            save_predictions(last_values, "best")
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
        values, selected = evaluate()
        error = max(
            float(np.max(np.abs(v - np.load(out / f"best_{name}.npz")["probabilities"])))
            for name, v in values.items()
        )
        if error > 1e-6:
            raise ValueError("selected checkpoint replay mismatch")
        secondary = {}
        for name, (c, y, offsets) in cohorts.items():
            reverse = np.array([3, 2, 1, 0, 4], np.uint8)[c[:, ::-1]].copy()
            reverse_offsets = [98304 - offset - 16384 for offset in offsets]
            native32 = predict_32k(model, c, offsets)
            rc32 = predict_32k(model, reverse, reverse_offsets)
            average = (native32 + restored_rc(rc32)) / 2
            np.savez_compressed(out / f"selected32_{name}.npz", native=native32, rc_average=average)
            secondary[name] = dict(
                native32=checked_metrics(native32, y, c, offsets),
                rc_average32=checked_metrics(average, y, c, offsets),
            )
        write(
            out / "report.json",
            dict(
                status="COMPLETE_MATCHED_DATA_AND_FFN_CAPACITY_SCREEN",
                arm=p["arm"],
                model_variant=p["model_variant"],
                train_data=p["train_data"],
                dice_weight=p["dice_weight"],
                config_sha256=sha(config),
                parameters=sum(x.numel() for x in model.parameters()),
                steps_completed=steps,
                microsteps=microsteps,
                best_step=best_step,
                initial=initial,
                selected=selected,
                last=last_scores,
                secondary=secondary,
                initial_macro_genus_f1=joint_key(initial)[0],
                selected_macro_genus_f1=joint_key(selected)[0],
                initial_macro_genus_brier=-joint_key(initial)[1],
                selected_macro_genus_brier=-joint_key(selected)[1],
                history=history,
                seconds=time.monotonic() - tick,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                best_sha256=sha(out / "best.pt"),
                last_sha256=sha(out / "last.pt"),
                checkpoint_replay_max_abs_error=error,
                last_checkpoint_saved=True,
                optimizer_resume_state_saved=False,
                independent_test=False,
                reserved_assessment_opened=False,
                objective="BCE only, same sampled-base budget and optimizer recipe across the three arms",
                criterion="minimum mean16kb Brier; each genus Brier no worse than parent, each F1 at least parent minus0.01; parent fallback",
                scope="Single-seed fixed-update screen; added data and extraFFN capacity assessed separately, not a proof of converged capacity limits or Carbon superiority",
            ),
        )
    except Exception as error:
        if not (out / "last.pt").exists():
            save_weights(model, out / "last.pt")
        write(
            out / "failure.json",
            dict(
                error_type=type(error).__name__, error=str(error), seconds=time.monotonic() - tick
            ),
        )
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    train(args.config, args.out)
