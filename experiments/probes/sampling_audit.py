"""Read-only sampling audit. See sampling_audit.SETUP.md for input units and decision rules."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/temporal"
CHECKPOINT = ROOT / "src/model/_checkpoints/DeepPruner-best-kitti.tar"
FRAMES = range(270, 307)
SMOKE_FRAMES = (270, 290, 306)
BATCH1 = [f"{kind}_seed{i}" for kind in ("FULL", "CAP16x18", "CAP8x9") for i in range(3)]
BATCH2 = ["ALL_seed0", "NEAR_seed0"] + [f"FAR_seed{i}" for i in range(3)]
WORKING = {"FULL_seed1", "CAP16x18_seed0", "CAP16x18_seed1", "CAP8x9_seed1"}
SCENE = dict(scene="18", variation="clone", model="DeepPruner", reference_frame=296,
             target_id=5, round=300)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def record(path, manifest):
    key = str(path)
    if key not in manifest["inputs"]:
        manifest["inputs"][key] = digest(path)
    return manifest["inputs"][key]


def save_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def run_dir(board):
    batch = "bandwidth" if board in BATCH1 else "transfer"
    return RESULTS / batch / ("deeppruner_" + board)


def group(board):
    if board in BATCH1:
        return "batch1_working" if board in WORKING else "batch1_other"
    return "batch2"


def band(frame):
    if frame <= 285:
        return "far"
    return "mid" if frame <= 300 else "near"


def read_scores(path, select):
    scores = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if not select(row):
                continue
            frame = int(row["frame"])
            key = (row.get("board", ""), frame)
            value = float(row["suppression"])
            if key in scores or not np.isfinite(value):
                raise ValueError(f"{path}: duplicate or nonfinite score {key}")
            scores[key] = value
    return scores


def write_original_frame(out, frame, predictions, truth):
    """Store native-resolution disparity, not a colourized depth preview."""
    original = np.asarray(predictions, dtype=np.float32)
    truth = np.asarray(truth, dtype=np.float32)
    if truth.ndim != 2 or original.shape != (3, *truth.shape):
        raise ValueError(f"frame {frame}: prediction and ground-truth shapes disagree")
    if not np.isfinite(original).all():
        raise ValueError(f"frame {frame}: nonfinite original-image prediction")
    valid = np.isfinite(truth) & (truth > 0)
    if not valid.any():
        raise ValueError(f"frame {frame}: no valid ground truth")
    errors = original[:, valid].astype(np.float64) - truth[valid]
    spread = np.ptp(original[:, valid], axis=0)
    np.savez_compressed(out / f"{frame}.npz", frame=frame, O=original, gt=truth)
    return dict(frame=frame, valid_pixels=int(valid.sum()), epe_px=float(np.abs(errors).mean()),
                bias_px=float(errors.mean()), repeat_spread_p95_px=float(np.percentile(spread, 95)))


def original_control(out, manifest):
    """Collect the shared O control once per frame from unchanged VKITTI stereo RGB."""
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    from config import Config
    from model.stereo_model import StereoModel
    from utils.dataset import VirtualKITTI2Loader

    cfg_path = ROOT / "src/config/temporal/deeppruner.py"
    record(cfg_path, manifest)
    record(CHECKPOINT, manifest)
    cfg = Config.fromfile(str(cfg_path))
    if not torch.cuda.is_available():
        raise ValueError("original needs the server's DeepPruner CUDA environment")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(0)  # Seed once; do not replay the same RNG state for each repeat.
    loader = VirtualKITTI2Loader(cfg.dataset.root, SCENE["scene"], SCENE["variation"])
    record(loader.scene_dir / "extrinsic.txt", manifest)
    model = StereoModel(method="deeppruner", device=device)
    model.restore_model(str(CHECKPOINT))
    model.eval()
    manifest.update(frames=list(SMOKE_FRAMES), repeats=3, seed=0, torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(device), dataset_root=str(cfg.dataset.root))
    rows = []
    with torch.no_grad():
        for frame in SMOKE_FRAMES:
            file_id = f"{frame:05d}"
            if loader.frame_indices.get(frame) != file_id:
                raise ValueError(f"frame {frame}: file mapping differs from the reference clip")
            for kind, camera in (("rgb", 0), ("rgb", 1), ("depth", 0)):
                record(loader.scene_dir / loader.file_templates[kind].format(camera, file_id), manifest)
            pair = loader.get_stereo_pair(frame)
            views = []
            for side in ("left", "right"):
                rgb = torch.from_numpy(pair[side]["rgb"]).permute(2, 0, 1).unsqueeze(0)
                views.append(rgb.to(device, torch.float32) / 255.0)
            depth = pair["left"]["depth"]
            if depth is None or views[0].shape != views[1].shape or tuple(views[0].shape[-2:]) != depth.shape:
                raise ValueError(f"frame {frame}: missing or mismatched RGB/depth")
            gt = loader.compute_disparity_from_depth(depth, frame_idx=frame)
            gt[depth >= np.float32(655.35)] = np.nan  # VKITTI far-plane clipping, not measured depth
            predictions = [model.forward(*views)[0, 0].detach().cpu().numpy() for _ in range(3)]
            rows.append(write_original_frame(out, frame, predictions, gt))
    save_rows(out / "original.csv", rows)


def archive(out, manifest):
    path = RESULTS / "robustness_probe/batch1/per_frame.csv"
    record(path, manifest)
    clean = read_scores(path, lambda r: r["condition"] == "clean" and int(r["draw"]) == 0)
    checks, inventory = [], []
    for board in BATCH1 + BATCH2:
        folder = run_dir(board)
        check = dict(board=board, group=group(board))
        history = {}
        try:
            for name in ("round300/_unit.npy", "effect.csv", "deeppruner.py"):
                record(folder / name, manifest)
            history = read_scores(folder / "effect.csv", lambda r: int(r["round"]) == 300)
            a = [history["", i] for i in FRAMES]
            if board in BATCH1:
                b = [clean[board, i] for i in FRAMES]
                delta = float(np.mean(b) - np.mean(a))
                corr = float(np.corrcoef(a, b)[0, 1]) if min(np.std(a), np.std(b)) else None
                passed = abs(delta) <= 0.05 and corr is not None and corr >= 0.90
                check.update(status="pass" if passed else "failed", mean_diff=delta, pearson=corr)
            else:
                check["status"] = "no_independent_A"
        except (OSError, KeyError, ValueError) as exc:
            check.update(status="invalid", reason=str(exc))
        checks.append(check)
        for i in FRAMES:
            inventory.append(dict(board=board, frame=i, band=band(i), farthest=i <= 273,
                                  historical=history.get(("", i)), clean=clean.get((board, i))))
    save_rows(out / "archive.csv", checks)
    save_rows(out / "inventory.csv", inventory)
    manifest["archive_status"] = dict(Counter(r["status"] for r in checks))
    return all(r["status"] in ("pass", "no_independent_A") for r in checks)


def pixel_average(chart, n):
    """Midpoint quadrature over a unit pixel, not smoothing a sampled raster."""
    t = (np.arange(n) + 0.5) / n
    return float(np.mean(chart(t[:, None], t[None, :])))


def visibility(image, interior, triples, threshold):
    if image.ndim != 2 or image.dtype.kind != "f" or not np.isfinite(image).all():
        raise ValueError("expected finite float luminance plane")
    if np.min(image) < 0 or np.max(image) > 1:
        raise ValueError("luminance outside [0,1]")
    if interior.dtype != bool or interior.shape != image.shape:
        raise ValueError("interior mask and eye image must agree")
    if triples.ndim != 2 or triples.shape[1] != 3 or triples.dtype.kind not in "iu":
        raise ValueError("expected integer triples of shape (N,3)")
    if np.any(triples < 0) or np.any(triples >= image.size):
        raise ValueError("out-of-range correspondence")
    valid = triples[interior.ravel()[triples].all(axis=1)]
    anchors = valid[:, 0]
    if len(np.unique(anchors)) != len(anchors) or np.any(np.diff(np.sort(valid, axis=1)) == 0):
        raise ValueError("duplicate anchor or identical locations in a triple")
    if len(valid) < 16:
        return "indeterminate", None, None
    anchor, repeat, control = image.ravel()[valid].astype(np.float64).T
    score = float(np.mean(np.abs(anchor - control) - np.abs(anchor - repeat)))
    contrast = float(np.std(image[interior], dtype=np.float64))
    state = "visible" if score > threshold and contrast >= 2 / 255 else "not_detected"
    return state, score, contrast


def calibration():
    charts = [
        ("constant", lambda y, x: 0.3 + 0 * (y + x), 0.3),
        ("slanted_edge", lambda y, x: x > 0.17 + 0.43 * y, 1 - 0.17 - 0.43 / 2),
        ("periodic", lambda y, x: ((x + y) % 0.25) < 0.125, 0.5),
    ]
    report = {}
    for name, chart, expected in charts:
        coarse, fine = (pixel_average(chart, n) for n in (16, 64))
        e16, e64 = (1e-6, 1e-6) if name == "constant" else (1/16, 1/64)
        if abs(coarse - expected) > e16 or abs(fine - expected) > e64 or abs(coarse - fine) > e16 + e64:
            raise ValueError(f"{name}: area calibration failed")
        report[name] = dict(expected=expected, center=float(chart(0.5, 0.5)), n16=coarse, n64=fine)
    y, x = np.indices((24, 48))
    index = (y * 48 + x)[:, :-12].ravel()
    triples = np.column_stack([index, index + 8, index + 12])
    mask = np.ones(x.shape, bool)
    threshold = 0.0
    for heldout in (False, True):
        phase = 1.5 if heldout else 0
        rng = np.random.RandomState(73 if heldout else 17)
        positive = 0.5 + 0.25 * np.cos((x + phase) * (2 * np.pi / 8))
        negative = rng.permutation(positive.ravel()).reshape(x.shape)
        constant = np.full(x.shape, 0.5)
        measurements = [visibility(img, mask, triples, threshold) for img in (positive, negative, constant)]
        scores = [m[1] for m in measurements]
        if heldout:
            if [m[0] for m in measurements] != ["visible", "not_detected", "not_detected"]:
                raise ValueError("held-out visibility calibration failed")
        else:
            if scores[0] <= max(scores[1:]):
                raise ValueError("calibration charts do not separate")
            threshold = (scores[0] + max(scores[1:])) / 2
        report["heldout_scores" if heldout else "calibration_scores"] = scores
    report["visibility_threshold"] = threshold
    return report


def response(values, margin, noise):
    if len(values) < 3:
        return "indeterminate"
    lo, hi = min(values) - noise, max(values) + noise
    if lo > margin:
        return "positive"
    if hi < -margin:
        return "reverse"
    if lo >= -margin and hi <= margin:
        return "negligible"
    return "indeterminate"


def score_pair(data, threshold, margin, noise):
    row = {}
    masks = {k: data[k] for k in ("interior_left", "interior_right", "boundary_left")}
    inner, boundary = masks["interior_left"], masks["boundary_left"]
    if boundary.dtype != bool or boundary.shape != inner.shape or (inner & boundary).any():
        raise ValueError("invalid or overlapping boundary mask")
    for eye in ("left", "right"):
        triples = data["triples_" + eye]
        for mode in ("A", "B"):
            key = mode + "_V_" + eye
            state, score, contrast = visibility(data[mode + "_" + eye],
                                                masks["interior_" + eye], triples, threshold)
            row[key] = state
            row[key + "_score"] = score
            row[key + "_contrast"] = contrast
    for mode in ("A", "B"):
        eyes = {row[mode+"_V_left"], row[mode+"_V_right"]}
        row[mode+"_V"] = eyes.pop() if len(eyes) == 1 else (
            "indeterminate" if "indeterminate" in eyes else "one_eye")

    gt = data["gt"]
    preds = {k: data[k] for k in ("O", "A_U", "A_T", "B_U", "B_T")}
    shape = preds["O"].shape
    if gt.dtype.kind != "f" or gt.shape != inner.shape or len(shape) != 3 or shape[1:] != gt.shape or not shape[0]:
        raise ValueError("expected GT (H,W), predictions (K,H,W), K>0")
    valid = np.isfinite(gt) & (gt > 0)
    for pred in preds.values():
        if pred.dtype.kind != "f" or pred.shape != shape:
            raise ValueError("expected same float prediction shape for every condition")
        valid &= np.isfinite(pred).all(axis=0)
    row["repeats"] = shape[0]
    for region, mask in (("internal", inner), ("boundary", boundary)):
        keep = valid & mask
        row[region+"_pixels"] = int(keep.sum())
        if not keep.any():
            for mode in ("A", "B"):
                row[f"{region}_{mode}_state"] = "indeterminate"
            continue
        truth = gt[keep].astype(np.float64)
        orig = preds["O"][:, keep].astype(np.float64)
        for mode in ("A", "B"):
            uniform = preds[mode+"_U"][:, keep].astype(np.float64)
            texture = preds[mode+"_T"][:, keep].astype(np.float64)
            diff = uniform - texture
            repeats = diff.mean(axis=1)
            prefix = f"{region}_{mode}_"
            metrics = {
                "R": float(repeats.mean()), "R_min": float(repeats.min()), "R_max": float(repeats.max()),
                "state": response(repeats, margin, noise),
                "p10": float(np.percentile(diff, 10)), "p90": float(np.percentile(diff, 90)),
                "O_minus_U": float((orig - uniform).mean()), "O_minus_T": float((orig - texture).mean()),
                "suppression": float(1 - texture.mean() / truth.mean()),
                "O_EPE": float(np.abs(orig - truth).mean()), "U_EPE": float(np.abs(uniform - truth).mean()),
                "T_EPE": float(np.abs(texture - truth).mean()),
            }
            row.update({prefix + name: value for name, value in metrics.items()})
        row[region + "_delta_R"] = row[region + "_B_R"] - row[region + "_A_R"]
    return row


def check_measurements(threshold):
    """Analytic measurement fixtures; no model, data loader or trained texture."""
    height, width = 8, 32
    y, x = np.indices((height, width))
    chart = 0.5 + 0.25 * np.cos(x * np.pi / 4)
    flat = np.full_like(chart, 0.5)
    anchor = (y * width + x)[:, :-12].ravel()
    triples = np.column_stack((anchor, anchor + 8, anchor + 12))
    interior = x > 0
    orig = np.full((3, height, width), 12.0)
    data = dict(A_left=chart, B_left=chart, A_right=chart, B_right=flat,
                interior_left=interior, boundary_left=~interior, interior_right=interior,
                triples_left=triples, triples_right=triples, gt=orig[0], O=orig,
                A_U=orig, A_T=orig - 2, B_U=orig, B_T=orig + 1)
    # Extreme boundary changes must not leak into the interior.
    data["A_T"][:, ~interior] = -100
    row = score_pair(data, threshold, 0.5, 0.1)
    expected = dict(A_V="visible", B_V="one_eye", internal_A_state="positive",
                    internal_B_state="reverse", internal_A_R=2, internal_B_R=-1,
                    internal_delta_R=-3, boundary_A_R=112)
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"synthetic fixture {key}: expected {value}, got {row[key]}")
    data["A_T"] = orig
    if score_pair(data, threshold, 0.5, 0.1)["internal_A_state"] != "negligible":
        raise ValueError("identical predictions misclassified")
    data["interior_left"] = np.zeros_like(interior)
    empty = score_pair(data, threshold, 0.5, 0.1)
    if empty["internal_pixels"] or empty["internal_A_state"] != "indeterminate" or "internal_A_R" in empty:
        raise ValueError("empty interior incorrectly scored")
    if response([0.5, 0.5, 0.5], 0.5, 0.1) != "indeterminate" or response([2], 0.5, 0) != "indeterminate":
        raise ValueError("noise or insufficient replication ignored")
    return "pass"


def load_protocol(folder, manifest):
    path = folder / "protocol.json"
    record(path, manifest)
    spec = json.loads(path.read_text())
    for k, v in SCENE.items():
        if spec.get(k) != v:
            raise ValueError(f"protocol {k} must equal {v}")
    if spec.get("checkpoint_sha256") != record(CHECKPOINT, manifest):
        raise ValueError("protocol checkpoint does not match reference")
    for k in ("area_method", "geometry_id", "noise_source"):
        if not isinstance(spec.get(k), str) or not spec[k].strip():
            raise ValueError(f"protocol needs {k}")
    margin, noise = float(spec["response_margin_px"]), float(spec["noise_bound_px"])
    if not np.isfinite([margin, noise]).all() or margin <= 0 or noise < 0:
        raise ValueError("invalid practical margin or noise bound")
    manifest["protocol"] = spec
    return margin, noise


def paired(folder, smoke, out, manifest):
    margin, noise = load_protocol(folder, manifest)
    threshold = manifest["calibration"]["visibility_threshold"]
    rows = []
    for board in (["FULL_seed1"] if smoke else BATCH1+BATCH2):
        for frame in (SMOKE_FRAMES if smoke else FRAMES):
            path = folder / board / f"{frame}.npz"
            row = dict(board=board, group=group(board), frame=frame, band=band(frame), farthest=frame<=273)
            try:
                unit_hash = record(run_dir(board) / "round300/_unit.npy", manifest)
                record(path, manifest)
                with np.load(path, allow_pickle=False) as data:
                    if (data["board"].item(), data["frame"].item(), data["unit_sha256"].item()) != (board, frame, unit_hash):
                        raise ValueError("sample identity mismatch")
                    row.update(score_pair(data, threshold, margin, noise))
                row["status"] = "ok"
            except (OSError, KeyError, ValueError, EOFError, BadZipFile) as exc:
                row.update(status="invalid_or_missing", reason=str(exc))
            rows.append(row)
    save_rows(out / "paired.csv", rows)
    counts = Counter()
    for r in rows:
        transition = tuple(r.get(k, "unavailable") for k in ("A_V", "B_V", "internal_A_state", "internal_B_state"))
        for subset in ([r["band"], "farthest4"] if r["farthest"] else [r["band"]]):
            counts[(r["board"], subset, r["status"], *transition)] += 1
    columns = ("board", "subset", "status", "V_A", "V_B", "R_A", "R_B", "n")
    save_rows(out / "summary.csv", [dict(zip(columns, (*key, n))) for key, n in sorted(counts.items())])
    manifest["pair_status"] = dict(Counter(r["status"] for r in rows))
    return all(r["status"] == "ok" for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "archive", "original", "smoke", "full"))
    parser.add_argument("--pairs", type=Path, help="directory of previously recorded paired measurements")
    parser.add_argument("--out", type=Path, help="new output directory; never overwrite")
    args = parser.parse_args()
    if (args.stage in ("smoke", "full")) != (args.pairs is not None):
        parser.error("only smoke/full require --pairs")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = args.out or RESULTS / "sampling_audit" / (stamp + "_" + args.stage)
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(stage=args.stage, argv=sys.argv[1:], inputs={}, utc=stamp, config=SCENE,
                    numpy=np.__version__, python=sys.version, frames=[270, 306], code_sha256=digest(Path(__file__)))
    try:
        rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
        manifest["git_rev"] = rev.stdout.strip() if rev.returncode == 0 else None
    except OSError:
        manifest["git_rev"] = None
    try:
        manifest["calibration"] = calibration()
        manifest["synthetic_measurement_check"] = check_measurements(manifest["calibration"]["visibility_threshold"])
        ok = True
        if args.stage == "original":
            original_control(out, manifest)
        elif args.stage == "archive":
            record(CHECKPOINT, manifest)
            ok = archive(out, manifest)
        elif args.pairs is not None:
            ok = paired(args.pairs, args.stage == "smoke", out, manifest)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        manifest["error"] = str(exc)
        ok = False
    manifest["status"] = "pass" if ok else "failed"
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"{manifest['status']}: {out}")
    if not ok:
        print(manifest.get("error", "Inspect row-level statuses in the output."), file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
