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


def train_fold(model, shards, method, holdout, out):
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
    if counts != {"dusk_clear_0":3377, "night_rain_0":3108, "night_rain_1":1864, "night_rain_2":647}:
        raise ValueError("Incomplete fold data")
    train_drives = sorted(d for d in ids if d != holdout)
    if len(train_drives) != 3:
        raise ValueError("Invalid held-out drive")
    for rows in ids.values():
        rows.sort(key=lambda row: row[0].frame_ids[row[1]])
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
    torch.manual_seed(2026)
    trainable = configure(model, method)
    if initial is not None:
        model.eval()
        adapted = parity_prediction()
        for key, before, after in zip(("boxes", "labels", "scores"), initial, adapted):
            if not torch.equal(before, after):
                raise ValueError("A4 initial {} mismatch after RNG replay. Shapes {} and {}".format(
                    key, tuple(before.shape), tuple(after.shape)))
        print("A4_INITIAL_PARITY", holdout, flush=True)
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
        if (step+1) % 16 == 0:
            tmp = out/"training-state.tmp"
            torch.save(dict(method=method, holdout=holdout, updates=step+1, losses=history, active=sorted(active),
                            order=split, frozen=frozen, optimizer=optimizer.state_dict(),
                            trainable={k:v.detach().cpu() for k,v in trainable.items()}), str(tmp))
            os.replace(str(tmp), str(state_path))
            print("ADAPTATION_UPDATES", method, holdout, step+1, flush=True)
    if set(trainable) != active or freeze_digest(model) != frozen:
        raise ValueError("Gradient coverage or frozen-state verification failed")
    model.eval()
    for shard in shards:
        if shard.drive == holdout:
            run_shard(model, shard, out)
