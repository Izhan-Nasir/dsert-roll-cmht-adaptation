"""Offline paired rendering and exploratory fixed-cutoff matching."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import itertools
import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0,str(REPO/'scripts'))
from convert_cmht_geometry import region_mask
ROOT = Path.home()/'dsert-build'
M3 = ROOT/'private-M3-sealed-v1-W6eREP'
ADAPTED = ROOT/'private-M4-heldout-20261206-v1'
SENSORS = ROOT/'private-bulk-acquisition-20261206-v1'
MODES = ('Frozen','A3','A4')
SIGNS = np.asarray(list(itertools.product((-.5,.5), repeat=3)))
EDGES = [(i,j) for i,j in itertools.combinations(range(8),2)
         if np.count_nonzero(SIGNS[i]!=SIGNS[j])==1]
COLORS = dict(gt='#171d2b', proposal='#8394a5', tp='#127761', fp='#c14c35', missed='#85489a')
plt.rcParams.update({'font.size':9,'svg.fonttype':'none','pdf.fonttype':42})


def read(p):
    return json.loads(p.read_text())


def dump(p, obj):
    p.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')


def overlap(gt, pred):
    """Yaw-only 3D IoU in the original LiDAR frame."""
    values = np.zeros((len(gt),len(pred)))
    if not values.size:
        return values
    def rect(b):
        return ((float(b[0]),float(b[1])),(float(b[3]),float(b[4])),float(np.degrees(b[6])))
    volumes = np.prod(pred[:,3:6],axis=1)
    radii = np.linalg.norm(pred[:,3:5],axis=1)/2
    rectangles = [rect(b) for b in pred]
    for i,g in enumerate(gt):
        v = np.prod(g[3:6])
        z = np.minimum(g[2]+g[5]/2,pred[:,2]+pred[:,5]/2)-np.maximum(g[2]-g[5]/2,pred[:,2]-pred[:,5]/2)
        candidates = np.flatnonzero((z>0) & (np.linalg.norm(pred[:,:2]-g[:2],axis=1) <=
                                    radii+np.linalg.norm(g[3:5])/2))
        a = rect(g)
        for j in candidates:
            _, polygon = cv2.rotatedRectangleIntersection(a,rectangles[j])
            if polygon is not None:
                inter = min(v, volumes[j], abs(cv2.contourArea(polygon))*z[j])
                values[i,j] = inter/(v+volumes[j]-inter)
    return values


def inspect(gt, record):
    pred = record['pred_boxes'][:,:7]
    keep = (record['pred_labels']==1) & region_mask(pred)
    pred, scores = pred[keep], record['pred_scores'][keep]
    props, confidence = record['rois'][0,:,:7], record['roi_scores'][0]
    valid = np.flatnonzero((props[:,3:6]>0).all(axis=1))
    order = valid[np.argsort(-confidence[valid],kind='mergesort')[:100]]
    props, confidence = props[order], confidence[order]
    prop_hit = (overlap(gt,props)>=.5).any(axis=1)
    ious = overlap(gt,pred)
    gt_match, pred_match = linear_sum_assignment(-np.where(ious>=.5,ious,0)) if ious.size else ([],[])
    match = {int(i):int(j) for i,j in zip(gt_match,pred_match) if ious[i,j]>=.5}
    return dict(pred=pred, scores=scores, props=props, proposal_scores=confidence, reached=prop_hit, ious=ious, match=match)


def update(counter, gt, density, rows):
    breaks = (0,20,40,70.0001)
    ranges = np.hypot(gt[:,0],gt[:,1])
    for m,x in rows.items():
        c = counter[m]
        c['gt'] += len(gt)
        c['detections'] += len(x['pred'])
        c['fp'] += len(x['pred'])-len(x['match'])
        c['fn'] += len(gt)-len(x['match'])
        c['fp_score_sum'] += float(sum(s for j,s in enumerate(x['scores']) if j not in x['match'].values()))
        for i,(radius,points) in enumerate(zip(ranges,density)):
            matched = i in x['match']
            reached = x['reached'][i]
            c['proposal_miss'] += int(not reached)
            c['reached_but_unmatched'] += int(reached and not matched)
            c['reached_and_matched'] += int(reached and matched)
            c['matched_despite_top100_miss'] += int(not reached and matched)
            r = ['0–20m','20–40m','40–70m'][np.searchsorted(breaks,radius,side='right')-1]
            p = '0 points' if points==0 else ('1–4 points' if points<5 else '5+ points')
            for bucket in (r,p):
                stat = counter['strata'].setdefault(bucket,{}).setdefault(m,Counter())
                stat['gt'] += 1
                stat['matched'] += int(matched)
                stat['proposal_miss'] += int(not reached)
            frozen = rows['Frozen']
            if matched:
                j = x['match'][i]
                c['matched_iou_sum'] += float(x['ious'][i,j])
                c['matched_score_sum'] += float(x['scores'][j])
                c['matched_center_error_m_sum'] += float(np.linalg.norm(x['pred'][j,:3]-gt[i,:3]))
                if i in frozen['match'] and m!='Frozen':
                    k = frozen['match'][i]
                    c['common_matches'] += 1
                    c['paired_score_delta_sum'] += float(x['scores'][j]-frozen['scores'][k])
                    c['paired_iou_delta_sum'] += float(x['ious'][i,j]-frozen['ious'][i,k])
            if m!='Frozen':
                c['gain_matches'] += int(matched and i not in frozen['match'])
                c['lost_matches'] += int(not matched and i in frozen['match'])


def outline(ax, box, color, mode, style='-', label=None):
    angle = box[6]
    c,s = np.cos(angle),np.sin(angle)
    corners = (SIGNS*box[3:6]).dot([[c,s,0],[-s,c,0],[0,0,1]])+box[:3]
    if mode=='BEV':
        outline = corners[[0,2,6,4,0]]
        ax.plot(outline[:,0],outline[:,1],style,color=color,lw=.9)
        if label is not None:
            ax.text(box[0],box[1],label,color=color,fontsize=6,clip_on=True)
    else:
        for i,j in EDGES:
            ax.plot(*corners[[i,j]].T,linestyle=style,color=color,lw=.75)
        if label is not None:
            ax.text(*box[:3],label,color=color,fontsize=6)


def render(out, drive, idx, shard, gt, rows):
    root = SENSORS/shard
    raw = root/'raw'
    stem = '{:08d}.png'.format(idx)
    base = root/'processed_data'/drive
    lid = np.load(str(base/'LIDAR_LIVOX_Tilted'/('{:04d}.npy'.format(idx))),allow_pickle=False)
    lidar = np.stack([lid[k] for k in ('x','y','z')],axis=1)
    radar = None
    if drive=='dusk_clear_0':
        rad = np.load(str(base/'RADAR_Tilted'/('{:04d}.npy'.format(idx))),allow_pickle=False)
        radar = np.stack([rad[k] for k in ('x','y','z')],axis=1)
    fig = plt.figure(figsize=(14,10),facecolor='white')
    fig.suptitle('{}  |  Original frame {}'.format(drive,idx),fontweight='bold',fontsize=15)
    grid = fig.add_gridspec(3,6,height_ratios=[.72,1,1],top=.93,bottom=.10,left=.06,right=.96,hspace=.48,wspace=.65)
    for j, (name,folder) in enumerate((('Original RGB','front'),('Original thermal','ir'))):
        ax = fig.add_subplot(grid[0,3*j:3*j+3])
        image=cv2.imread(str(raw/'camera'/folder/stem),cv2.IMREAD_UNCHANGED)
        assert image is not None, (drive,idx,folder)
        ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB) if image.ndim==3 else image,
                  cmap='gray')
        ax.set_title(name); ax.set_axis_off()
    for row, mode in enumerate(('BEV','Perspective')):
        for j, method in enumerate(MODES):
            x = rows[method]
            ax = fig.add_subplot(grid[row+1,2*j:2*j+2],projection=None if row==0 else '3d')
            point = lidar[(lidar[:,0]>=0)&(lidar[:,0]<=70)&(abs(lidar[:,1])<=43)&
                          (lidar[:,2]>=-6)&(lidar[:,2]<=6)][::3]
            dims = 2 if row==0 else 3
            ax.scatter(*point[:,:dims].T,s=.24,c='#8d9ba7',alpha=.35,rasterized=True)
            if radar is not None:
                keep = (radar[:,0]>=0)&(radar[:,0]<=70)&(abs(radar[:,1])<=43)&(abs(radar[:,2])<=6)
                ax.scatter(*radar[keep,:dims].T,s=6,c='#e3a11e',marker='+')
            for p in x['props'][region_mask(x['props'])]:
                outline(ax,p,COLORS['proposal'],mode,':')
            for i,b in enumerate(gt):
                outline(ax,b,COLORS['gt'] if i in x['match'] else COLORS['missed'],mode)
            for k,(p,score) in enumerate(zip(x['pred'],x['scores'])):
                outline(ax,p,COLORS['tp'] if k in x['match'].values() else COLORS['fp'],mode,'--','{:.2f}'.format(score))
            ax.set(xlim=(0,70),ylim=(-43,43),xlabel='Forward (m)',ylabel='Lateral (m)',
                   title='{} · {} | {} TP / {} FP / {} FN'.format(method,mode,
                       len(x['match']),len(x['pred'])-len(x['match']),len(gt)-len(x['match'])))
            if row==0:
                ax.set_aspect('equal')
            else:
                ax.set_zlim(-6,6); ax.set_zlabel('Height (m)')
                ax.view_init(elev=27,azim=-65)
    names = [('Matched GT','gt'),('Unmatched GT','missed'),('Top-100 proposal','proposal'),
             ('Matched detection','tp'),('Unmatched detection','fp')]
    handles = [Line2D([0],[0],color=COLORS[key],label=name) for name,key in names]
    if radar is not None:
        handles.append(Line2D([0],[0],color='#e3a11e',marker='+',linestyle='',label='Retained radar'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.035),ncol=len(handles),frameon=False)
    fig.text(.5,.015,'Yaw-only scored boxes · drawn scores are native Vehicle confidences · point cloud thinned 3:1 for display',
             ha='center',color='#40515f')
    for extension in ('png','pdf'):
        fig.savefig(str(out/('{}-{:08d}.{}'.format(drive,idx,extension))),dpi=250)
    plt.close(fig)


def main(out, evidence):
    out.mkdir(mode=0o700)
    choices = read(REPO/'runs/local-m3-20261206-v1/neutral-examples.json')
    frozen = read(M3/'inputs/scoring-inputs.json')['modes']['CMHT']
    seal = read(ADAPTED/'prediction-seal.json')
    index = defaultdict(dict)
    for shard in sorted(seal['shards']):
        fit, name = shard.split('/')
        method, drive = fit.split('-',1)
        for frame, entry in read(ADAPTED/shard/'frames.json').items():
            index[(drive,int(frame))][method] = (ADAPTED/shard/entry['artifact'],name)
    scenarios = {}
    summary = {}
    details = {}
    for drive,choice in choices.items():
        counters = {m:Counter() for m in MODES}
        counters['strata'] = {}
        picked = dict(neutral=choice['frame'])
        candidates = {}
        frames = sorted(i for d,i in index if d==drive)
        for idx in frames:
            paths = index[drive,idx]
            target_file = Path(frozen['{}/{}'.format(drive,idx)]['path'])
            with ExitStack() as stack:
                records = {'Frozen':stack.enter_context(np.load(str(target_file),allow_pickle=False))}
                for method in MODES[1:]:
                    records[method] = stack.enter_context(np.load(str(paths[method][0]),allow_pickle=False))
                original = records['Frozen']
                gt = original['gt_boxes']
                eligible = (original['gt_names']=='Vehicle') & region_mask(gt)
                considered, density = gt[eligible],original['gt_lidar_points'][eligible]
                rows = {m:inspect(considered,rec) for m,rec in records.items()}
            update(counters,considered,density,rows)
            reached=rows['Frozen']['reached']
            any_final=(rows['Frozen']['ious']>=.5).any(axis=1)
            tests = {'proposal-miss':not reached.all(),
                     'successful-refinement':(reached&any_final).any(),
                     'failed-refinement-example':(reached&~any_final).any()}
            for key, found in tests.items():
                if found and key not in picked:
                    picked[key] = idx
            if idx in picked.values():
                candidates[idx] = (paths['A3'][1], considered, rows)
        for idx,(shard,gt,rows) in sorted(candidates.items()):
            render(out,drive,idx,shard,gt,rows)
            key = '{}/{}'.format(drive,idx)
            details[key] = {
                'purposes':[role for role,frame in picked.items() if frame==idx],
                'methods':{m:dict(matched_gt=x['match'],matched_iou={str(i):float(x['ious'][i,j])
                               for i,j in x['match'].items()},
                               vehicle_scores=x['scores'].tolist(), proposal_scores=x['proposal_scores'].tolist(),
                               reached=x['reached'].tolist()) for m,x in rows.items()}}
        scenarios[drive] = picked
        summary[drive] = counters
        print('{} · {} frames · {}'.format(drive,len(frames),picked),flush=True)
    dump(out/'scene-details.json',details)
    dump(evidence,dict(selection=scenarios, diagnostics=summary))


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
