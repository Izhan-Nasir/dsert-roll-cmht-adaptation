"""Class-agnostic proposal coverage of eligible Vehicles in the common region."""
import numpy as np

from waymo_vehicle_eval import region_mask


def bev_polygon(box):
    # Counterclockwise order for half-plane clipping.
    corners = np.array([[-1,-1], [1,-1], [1,1], [-1,1]], dtype=np.float64)
    corners *= box[3:5] / 2
    c, s = np.cos(box[6]), np.sin(box[6])
    return corners.dot(np.array([[c, s], [-s, c]])) + box[:2]


def cross(a, b):
    return a[0]*b[1] - a[1]*b[0]


def intersection_area(poly, clip):
    for i, start in enumerate(clip):
        edge = clip[(i+1) % len(clip)] - start
        vertices = []
        if not len(poly):
            return 0.
        previous = poly[-1]
        dp = cross(edge, previous-start)
        for current in poly:
            dc = cross(edge, current-start)
            if (dc >= 0) != (dp >= 0):
                vertices.append(previous + dp/(dp-dc)*(current-previous))
            if dc >= 0:
                vertices.append(current)
            previous, dp = current, dc
        poly = vertices
    if len(poly) < 3:
        return 0.
    p = np.asarray(poly)
    return abs(np.dot(p[:,0], np.roll(p[:,1], -1)) - np.dot(p[:,1], np.roll(p[:,0], -1))) / 2


def proposal_counts(row):
    boxes = np.asarray(row["truth"]["gt_boxes_livox"], dtype=np.float64)
    gt = boxes[region_mask(boxes) & (np.asarray(row["truth"]["name"]) == "Vehicle")]
    rois = np.asarray(row["proposal_boxes"], dtype=np.float64)
    if len(rois) > 100:
        raise ValueError("Expected the ranked top-100 proposals")
    hits = 0
    for b in gt:
        radius = np.hypot(b[3], b[4])/2 + np.hypot(rois[:,3], rois[:,4])/2
        candidates = rois[np.hypot(rois[:,0]-b[0], rois[:,1]-b[1]) <= radius]
        polygon = bev_polygon(b)
        for p in candidates:
            height = min(b[2]+b[5]/2, p[2]+p[5]/2) - max(b[2]-b[5]/2, p[2]-p[5]/2)
            if height <= 0:
                continue
            inter = height * intersection_area(polygon, bev_polygon(p))
            if inter >= 0.5 * (np.prod(b[3:6]) + np.prod(p[3:6]) - inter):
                hits += 1
                break
    return hits, len(gt)
