"""Census of original DSERT weights along the common LiDAR proposal path."""
import hashlib
import json


# Cumulative, downstream-first groups. A BEV block and its matching upsampling
# branch form one unit. The existing fusion convolution also processes the
# LiDAR BEV when the radar input is suppressed on a night drive.
GROUPS = [
    ("proposal head", ["lidar.dense_head"]),
    ("BEV fusion", ["lidar.backbone2d_radar.fusion"]),
    ("late BEV", ["lidar.backbone2d.blocks.1", "lidar.backbone2d.deblocks.1"]),
    ("early BEV", ["lidar.backbone2d.blocks.0", "lidar.backbone2d.deblocks.0"]),
] + [(name, ["lidar.backbone3d." + name]) for name in ("conv_out", "conv4", "conv3", "conv2", "conv1", "conv_input")]


def topology(model):
    description = {
        "modules": [(n, type(m).__module__, type(m).__name__, list(m._modules)) for n, m in model.named_modules()],
        "parameters": [(n, list(p.shape), str(p.dtype)) for n, p in model.named_parameters()],
        "buffers": [(n, list(b.shape), str(b.dtype)) for n, b in model.named_buffers()],
    }
    return hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()


def inventory(model):
    signature = topology(model)
    params = dict(model.named_parameters())
    total = sum(p.numel() for p in params.values())
    if total != 121712405:
        raise ValueError("Unexpected released parameter count: {}".format(total))
    target = 0.1 * total
    seen, rows = set(), []
    cumulative = 0
    for unit, prefixes in GROUPS:
        names = []
        for prefix in prefixes:
            found = sorted(n for n in params if n.startswith(prefix + "."))
            if not found or seen.intersection(found):
                raise ValueError("Missing or overlapping inventory block " + prefix)
            seen.update(found)
            names.extend(found)
        count = sum(params[n].numel() for n in names)
        cumulative += count
        rows.append(dict(unit=unit, modules=prefixes, count=count, cumulative=cumulative,
                         percent=100*cumulative/total, names=names))
    best = min(range(len(rows)), key=lambda i: abs(rows[i]["cumulative"]-target))
    selected = dict((name, list(params[name].shape)) for row in rows[:best+1] for name in row["names"])
    if signature != topology(model):
        raise ValueError("Inventory changed the model")
    return dict(total=total, target_percent=10.0, target_count=target, topology_sha256=signature,
                blocks=rows, candidate_modules=[p for row in rows[:best+1] for p in row["modules"]],
                candidate_tensors=selected, candidate_count=rows[best]["cumulative"],
                candidate_percent=rows[best]["percent"], all_eligible_count=cumulative,
                target_reachable_with_eligible_capacity=cumulative >= target)


def configure_capacity(model, report):
    from spconv.pytorch.conv import SparseConvolution

    selected = set(report["candidate_tensors"])
    params = dict(model.named_parameters())
    for name, param in params.items():
        param.requires_grad_(name in selected)
    if topology(model) != report["topology_sha256"]:
        raise ValueError("Selecting trainable tensors changed the model structure")
    model.eval()
    model.lidar.training = model.lidar.dense_head.training = model.lidar.roi_head.training = True
    # Sparse convolutions need training-mode masks for backward. Set their
    # flags directly so batch normalization and dropout stay in eval mode.
    for module in model.lidar.modules():
        if isinstance(module, SparseConvolution):
            module.training = True
    return {name: param for name, param in params.items() if param.requires_grad}


def check_training_path(model, dataset, split, report):
    """Probe existing gradients on up to two labeled training frames without an optimizer."""
    import numpy as np
    import torch
    from al3d_det.models import load_data_to_gpu

    train_ids = set(split[dataset.drive]["train"])
    samples = [i for i, info in enumerate(dataset.infos)
               if dataset.frame_ids[i] in train_ids and np.any(info["annos"]["name"] == "Vehicle")]
    if not samples:
        raise ValueError("No labeled training frames in the mounted development shard")
    samples = sorted(set((samples[0], samples[-1])))
    params = configure_capacity(model, report)
    selected = set(params)
    active, losses = set(), []
    torch.cuda.reset_peak_memory_stats()
    for i in samples:
        model.zero_grad()
        batch = dataset.collate_batch([dataset[i]])
        load_data_to_gpu(batch)
        batch.update(suppress_event=True, suppress_radar=dataset.suppress_radar)
        ret, _, _ = model(batch)
        loss = ret["loss"].mean()
        if not torch.isfinite(loss).item():
            raise ValueError("Nonfinite probe loss")
        loss.backward()
        for name in selected:
            grad = params[name].grad
            if grad is not None:
                if not torch.isfinite(grad).all().item():
                    raise ValueError("Nonfinite probe gradient in " + name)
                if grad.abs().max().item() > 0:
                    active.add(name)
        losses.append(float(loss.detach().item()))
        del ret, loss, batch
    return dict(drive=dataset.drive, frame_ids=[dataset.frame_ids[i] for i in samples], losses=losses,
                tensors_with_observed_nonzero_gradient=len(active),
                unverified_tensors=sorted(selected-active),
                peak_backward_bytes=torch.cuda.max_memory_allocated(), optimizer_steps=0)
