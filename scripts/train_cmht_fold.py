"""Fit one approved method, then predict its held-out CMHT drive."""
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from al3d_det.models import load_data_to_gpu
from cmht_adaptation import configure
from run_target_shard import run_shard


def freeze_digest(model):
    digest = hashlib.sha256()
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.requires_grad:
            continue
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def prediction_parity(reference, candidate):
    """Compare detections as a set with bounded FP32 tolerances."""
    boxes, labels, scores = reference
    other_boxes, other_labels, other_scores = candidate
    if any(a.shape != b.shape for a, b in zip(reference, candidate)):
        return False, {"detections": [len(labels), len(other_labels)]}
    if not len(labels):
        return True, {"detections": 0}
    box_delta = (boxes[:, None] - other_boxes[None, :]).abs().amax(dim=2)
    score_delta = (scores[:, None] - other_scores[None, :]).abs()
    same_class = labels[:, None] == other_labels[None, :]
    compatible = same_class & (box_delta <= 0.001) & (score_delta <= 0.0001)
    # Require one distinct candidate for every reference box, including ties.
    candidates = [row.nonzero().flatten().tolist() for row in compatible]
    owners = {}

    def match(index, visited):
        for detection in candidates[index]:
            if detection in visited:
                continue
            visited.add(detection)
            if detection not in owners or match(owners[detection], visited):
                owners[detection] = index
                return True
        return False

    passed = all(match(index, set()) for index in range(len(labels)))
    closest = box_delta.masked_fill(~same_class, float("inf")).argmin(dim=1)
    row = torch.arange(len(labels))
    return passed, {"detections": len(labels), "same_class_available": bool(same_class.any(dim=1).all()),
                    "max_nearest_box_delta": box_delta[row, closest].max().item(),
                    "max_nearest_score_delta": score_delta[row, closest].max().item()}


def train_fold(model, shards, method, holdout, out, recovery_split=None, capacity=None):
    out = out / method / holdout
    out.mkdir(parents=True, exist_ok=True)
    ids = {}
    seen = set()
    content_drives = {}
    for shard in shards:
        for idx, frame in enumerate(shard.frame_ids):
            identity = (shard.drive, frame)
            if identity in seen:
                raise ValueError("Duplicate drive/frame in training mounts")
            seen.add(identity)
            fingerprint = tuple((shard.streams[key][frame].CRC, shard.streams[key][frame].file_size)
                                for key in ("rgb", "ir", "lidar"))
            if content_drives.setdefault(fingerprint, shard.drive) != shard.drive:
                raise ValueError("Identical RGB, thermal and LiDAR file signatures across drives")
            ids.setdefault(shard.drive, []).append((shard, idx))
    counts = {d: len(v) for d, v in ids.items()}
    expected = {"dusk_clear_0":3377, "night_rain_0":3108, "night_rain_1":1864, "night_rain_2":647}
    if recovery_split is not None:
        if method not in ("heatmap", "geometry", "capacity") or holdout != "development":
            raise ValueError("Invalid development run")
        del expected["night_rain_2"]
    if counts != expected:
        raise ValueError("Incomplete fold data")
    train_drives = sorted(d for d in ids if d != holdout)
    if len(train_drives) != 3:
        raise ValueError("Invalid held-out drive")
    for rows in ids.values():
        rows.sort(key=lambda row: row[0].frame_ids[row[1]])
    if recovery_split is not None:
        from recovery_development import partition
        training, evaluation = partition(ids, recovery_split)
        ids = training
    rng = random.Random(2026)
    order = [rng.choice(ids[rng.choice(train_drives)]) for _ in range(256*4)]
    split = [(s.drive, s.frame_ids[i]) for s, i in order]
    (out/"frame-order.json").write_text(json.dumps(split))
    def parity_prediction():
        # Replay the same input preparation and forward RNG before and after
        # registering the adapters. Constructing those adapters consumes RNG.
        random.seed(2026)
        np.random.seed(2026)
        torch.manual_seed(2026)
        shard, idx = order[0]
        batch = shard.collate_batch([shard[idx]])
        load_data_to_gpu(batch)
        batch.update(suppress_event=True, suppress_radar=shard.suppress_radar)
        with torch.no_grad():
            pred, _ = model(batch)
        return [pred[0][key].detach().cpu() for key in ("pred_boxes", "pred_labels", "pred_scores")]

    model.eval()
    initial = parity_prediction() if method == "A4" else None
    repeated = parity_prediction() if method == "A4" else None
    torch.manual_seed(2026)
    if method == "capacity":
        from inventory_recovery_capacity import configure_capacity
        trainable = configure_capacity(model, capacity)
        (out/"active-parameters.json").write_text(json.dumps(
            {name: p.numel() for name, p in trainable.items()}, indent=2))
        torch.cuda.reset_peak_memory_stats()
    elif method not in ("heatmap", "geometry"):
        trainable = configure(model, method)
    else:
        from recovery_heatmap import configure_heatmap
        trainable = configure_heatmap(model, geometry=(method == "geometry"))
        (out/"active-parameters.json").write_text(json.dumps(
            {name: p.numel() for name, p in trainable.items()}, indent=2))
    if initial is not None:
        model.eval()
        adapted = parity_prediction()
        baseline_ok, baseline = prediction_parity(initial, repeated)
        adapted_ok, comparison = prediction_parity(initial, adapted)
        report = dict(baseline_repeat=baseline, adapter_comparison=comparison,
                      baseline_passed=baseline_ok, adapter_passed=adapted_ok,
                      box_atol=0.001, score_atol=0.0001)
        (out/"initial-parity.json").write_text(json.dumps(report, indent=2))
        print("A4_INITIAL_PARITY", holdout, json.dumps(report), flush=True)
        if not baseline_ok or not adapted_ok:
            raise ValueError("A4 initial predictions exceeded the parity tolerances")
        model.lidar.training = model.lidar.dense_head.training = model.lidar.roi_head.training = True
    frozen = freeze_digest(model)
    optimizer = torch.optim.AdamW(trainable.values(), lr=0.0001, weight_decay=0)
    state_path = out/"training-state.pt"
    start, history, active = 0, [], set()
    if state_path.exists():
        state = torch.load(str(state_path), map_location="cpu")
        if (state["method"], state["holdout"], state["frozen"], state["order"]) != (method, holdout, frozen, split):
            raise ValueError("Incompatible training checkpoint")
        with torch.no_grad():
            for name, param in trainable.items():
                param.copy_(state["trainable"][name])
        optimizer.load_state_dict(state["optimizer"])
        start, history, active = state["updates"], state["losses"], set(state["active"])
    for step in range(start, 256):
        optimizer.zero_grad()
        loss_sum = 0.
        for j in range(4):
            draw = step*4+j
            seed = 2026+draw
            np.random.seed(seed)
            random.seed(seed)
            torch.manual_seed(seed)
            shard, idx = order[draw]
            batch = shard.collate_batch([shard[idx]])
            load_data_to_gpu(batch)
            batch.update(suppress_event=True, suppress_radar=shard.suppress_radar)
            ret, _, _ = model(batch)
            loss = ret["loss"].mean()
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite training loss")
            (loss/4).backward()
            loss_sum += loss.item()/4
        for name, p in trainable.items():
            if p.grad is not None:
                if not torch.isfinite(p.grad).all().item():
                    raise ValueError("Nonfinite gradient in " + name)
                if p.grad.abs().max().item() > 0:
                    active.add(name)
        optimizer.step()
        history.append(loss_sum)
        first_capacity_step = method == "capacity" and step == 0
        if first_capacity_step:
            print("CAPACITY_FIRST_UPDATE peak_allocated_bytes", torch.cuda.max_memory_allocated(), flush=True)
        if first_capacity_step or (step+1) % 16 == 0:
            tmp = out/"training-state.tmp"
            torch.save(dict(method=method, holdout=holdout, updates=step+1, losses=history, active=sorted(active),
                            order=split, frozen=frozen, optimizer=optimizer.state_dict(),
                            trainable={k:v.detach().cpu() for k,v in trainable.items()}), str(tmp))
            os.replace(str(tmp), str(state_path))
            print("ADAPTATION_UPDATES", method, holdout, step+1, flush=True)
    if set(trainable) != active or freeze_digest(model) != frozen:
        raise ValueError("Gradient coverage or frozen-state verification failed")
    model.eval()
    if recovery_split is not None:
        for group, views in evaluation.items():
            folder = out / group
            folder.mkdir(exist_ok=True)
            for view in views:
                run_shard(model, view, folder)
        return
    for shard in shards:
        if shard.drive == holdout:
            run_shard(model, shard, out)
