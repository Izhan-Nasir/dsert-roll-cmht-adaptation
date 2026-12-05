"""Opt-in entry point for the pinned DSERT detector's research overlay."""
from dataclasses import dataclass

from al3d_det.models import build_network


@dataclass(frozen=True)
class Interventions:
    suppress_event: bool = False
    suppress_radar: bool = False


def build(model_cfg, num_class, dataset, interventions=Interventions()):
    """Default execution delegates to the unchanged detector factory."""
    if interventions.suppress_event or interventions.suppress_radar:
        raise NotImplementedError("Suppression awaits separate implementation approval")
    return build_network(model_cfg, num_class, dataset)
