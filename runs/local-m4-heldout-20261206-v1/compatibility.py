"""Numeric comparison at the approved tolerance, without study AP."""
import numpy as np
import cv2


def compare(ref,actual):
    shapes=dict(reference_shape=list(ref.shape),shape=list(actual.shape))
    if ref.shape!=actual.shape or ref.dtype!=actual.dtype:
        return dict(shapes,exact=False,passed=False,violation='shape_or_dtype')
    zero=ref==0
    delta=np.abs(actual.astype('float64')-ref.astype('float64'))
    tolerance=np.isclose(actual,ref,rtol=1e-5,atol=1e-6)
    return dict(shapes,exact=bool(np.array_equal(ref,actual)),passed=bool(tolerance.all()),
                mismatches=int(np.count_nonzero(~tolerance)),max_abs=float(delta.max()) if delta.size else 0.,
                max_relative_nonzero_reference=float((delta[~zero]/np.abs(ref[~zero])).max()) if (~zero).any() else 0.)


def recall_flags(gt, proposals):
    out=[]
    dims=proposals[:,3:6]
    pvol=np.prod(dims,axis=1)
    rects=[((float(p[0]),float(p[1])),(float(p[3]),float(p[4])),float(np.degrees(p[6]))) for p in proposals]
    for g in gt:
        volume=float(np.prod(g[3:6]))
        dz=np.minimum(g[2]+g[5]/2,proposals[:,2]+proposals[:,5]/2)-np.maximum(g[2]-g[5]/2,proposals[:,2]-proposals[:,5]/2)
        valid=np.flatnonzero((dz>0)&(np.minimum(volume,pvol)>=.5*np.maximum(volume,pvol))&
            (np.linalg.norm(proposals[:,:2]-g[:2],axis=1)<=.5*(np.linalg.norm(dims[:,:2],axis=1)+np.linalg.norm(g[3:5]))))
        rect=((float(g[0]),float(g[1])),(float(g[3]),float(g[4])),float(np.degrees(g[6])))
        match=False
        for i in valid:
            _,corners=cv2.rotatedRectangleIntersection(rect,rects[i])
            if corners is not None:
                inter=min(volume,float(pvol[i]),abs(cv2.contourArea(corners))*float(dz[i]))
                if inter>=.5*(volume+pvol[i]-inter):
                    match=True
                    break
        out.append(match)
    return out


def ordered_proposals(arrays):
    boxes=arrays['rois'][0,:,:7]
    scores=arrays['roi_scores'][0]
    indices=np.flatnonzero((boxes[:,3:6]>0).all(axis=1))
    top=indices[np.argsort(-scores[indices],kind='mergesort')[:100]]
    return boxes[top],len(indices)
