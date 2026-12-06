"""Compare default and event-suppressed forwards of one source sample."""
from contextlib import ExitStack

import torch


def verify_event_suppression(model, dataset, run_forward):
    roi = model.lidar.roi_head
    fusions = (roi.crossattention_head, roi.crossattention_pointhead)
    samples = []
    encoder_calls = []
    event_slots = []

    def capture_stage_one(_module, inputs):
        batch = inputs[0]
        samples.append(tuple(batch[key].detach().cpu().clone()
                             for key in ("batch_box_preds", "batch_cls_preds")))

    def capture_encoder(_module, _inputs):
        encoder_calls.append(True)

    def event_slot_hook(fusion):
        camera_index = fusion.image_list.index("camera_2")

        def capture_event_slot(_module, inputs):
            slot = inputs[0][:, camera_index]
            event_slots.append((slot.numel(), int(slot.ne(0).sum().item())))

        return capture_event_slot

    with ExitStack() as hooks:
        hooks.callback(roi.register_forward_pre_hook(capture_stage_one).remove)
        hooks.callback(model.camera.event_backbone.register_forward_pre_hook(capture_encoder).remove)
        run_forward(False)
        if len(encoder_calls) != 1:
            raise AssertionError("Default forward must invoke the event encoder once")
        for fusion in fusions:
            hooks.callback(fusion.cam_attn.register_forward_pre_hook(event_slot_hook(fusion)).remove)
        dataset.suppress_event = True
        try:
            detections = run_forward(True)
        finally:
            dataset.suppress_event = False

    if len(samples) != 2 or not all(torch.equal(before, after) for before, after in zip(*samples)):
        raise AssertionError("Event suppression changed first-stage boxes or logits")
    if len(encoder_calls) != 1:
        raise AssertionError("Suppressed forward invoked the event encoder")
    if not event_slots or any(size == 0 or nonzero for size, nonzero in event_slots):
        raise AssertionError("Expected nonempty, exactly zero event slots at camera attention")
    if not all(torch.isfinite(value).all() for value in detections):
        raise AssertionError("Suppressed detector produced nonfinite predictions")
    return {"stage_one_exact": True, "suppressed_encoder_calls": 0,
            "event_slot_sizes": [size for size, _ in event_slots],
            "detections": len(detections[1])}
