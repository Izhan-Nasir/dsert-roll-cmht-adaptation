"""Aggregate by frame and sequence and render the A6 diagnostics."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT=Path.home()/'dsert-build'
LAYERS=('vfe','conv1','conv2','conv3','conv4','conv_out','height','bev','radar_fusion','dense_input')
DRIVES=('dusk_clear_0','night_rain_1','night_rain_2')
COLORS=['#405b76','#137d62','#ab5f36']
LABELS=['Dusk','Night rain 1','Night rain 2']


def load(name,n):
    root=ROOT/name
    assert json.loads((root/'complete.json').read_text())['forwards']==n
    return [json.loads(p.read_text()) for p in sorted(root.glob('frame-*.json'))]


def drive(r):
    return r['frame']['frame'].rsplit('/',1)[0]


def selected(r):
    # The roster index is original GT index; find the recorded eligible target.
    v=r['frame']
    scores=[np.linalg.norm(np.asarray(b[3:6])-v['dimensions'])+abs(np.hypot(*b[:2])-v['distance']) for b in r['gt']]
    i=int(np.argmin(scores))
    assert scores[i]<1e-4
    return i


def obj(r,i):
    return dict(density=r['density'][i]/float(np.prod(r['gt'][i][3:6])),
                support=r['density'][i],proposal=r['proposal'][i]['iou'],final=r['final'][i]['iou'])


def aggregate(rows):
    obs=[obj(r,i) for r in rows for i in range(len(r['gt']))]
    anchors=[obj(r,selected(r)) for r in rows]
    values=[o['proposal'] for o in obs]
    recalls={str(t):sum(x>=t for x in values)/len(values) for t in (.25,.5,.7)}
    return dict(frames=len(rows),gt=len(obs),real_points=float(np.mean([r['real_points'] for r in rows])),
      volume_density_median=float(np.median([x['density'] for x in anchors])),
      proposal_mean=float(np.mean(values)),final_mean=float(np.mean([x['final'] for x in obs])),
      sequence_equal_proposal=float(np.mean([np.mean([x['iou'] for x in r['proposal']]) for r in rows])),
      sequence_equal_final=float(np.mean([np.mean([x['iou'] for x in r['final']]) for r in rows])),
      matches=sum(r['matches'] for r in rows),unmatched_gt=len(obs)-sum(r['matches'] for r in rows),
      unmatched_detection=sum(r['detections']-r['matches'] for r in rows),recall=recalls,
      layers={k:dict(occupancy=float(np.mean([r['captured'][k]['occupancy'] for r in rows])),
                     occupied_norm_mean=float(np.mean([r['captured'][k]['occupied']['norm_mean'] for r in rows])),
                     anchor_site_count=float(np.mean([r['captured'][k]['object_sites'][selected(r)]['sites'] for r in rows])))
              for k in LAYERS})


def comparison(src,tgt):
    out={}
    for k in LAYERS:
        def get(rows,metric):
            return np.asarray([r['captured'][k]['occupied']['norm_mean'] if metric=='norm'
                               else r['captured'][k]['occupancy'] for r in rows])
        result={}
        for metric in ('norm','occupancy'):
            a,b=get(src,metric),get(tgt,metric)
            median=np.median(a)
            mad=np.median(np.abs(a-median))*1.4826
            result[metric]=dict(source_median=float(median),target_median=float(np.median(b)),
               robust_shift=float((np.median(b)-median)/mad) if mad>0 else None,
               ratio=float(np.median(b)/median) if median else None)
        out[k]=result
    return out


def main(out):
    a=load('private-A6-features-20261207-v1',24)
    b=load('private-A6-thinned-20261207-v1',12)
    base={m:[r for r in a if r['frame']['mode']==m] for m in ('SE','SER')}
    thin={m:[r for r in b if r['frame']['mode']==m] for m in ('SE','SER')}
    targets={d:[r for r in a if drive(r)==d] for d in DRIVES}
    for m in base:
        for u,v in zip(base[m],thin[m]):
            assert u['frame']==v['frame'] and u['gt']==v['gt'] and u['real_input_sha256']==v['real_input_sha256']
            assert v['real_points']==u['real_points']//5
    for u,v in zip(thin['SE'],thin['SER']):
        assert u['retained_ordinal_sha256']==v['retained_ordinal_sha256']
    out.mkdir()
    groups={}
    effects={}
    for k,t in targets.items():
        src=base['SE' if k==DRIVES[0] else 'SER']
        groups[k]=aggregate(t)
        effects[k]=dict(full=comparison(src,t),common_range=comparison([r for r in src if r['frame']['distance']<20],t))
    intervention={m:dict(original=aggregate(base[m]),thinned=aggregate(thin[m]),
          pairs=[dict(frame=r['frame']['frame'],before=[obj(r,i) for i in range(len(r['gt']))],
                after=[obj(s,i) for i in range(len(s['gt']))]) for r,s in zip(base[m],thin[m])]) for m in base}
    coupling={}
    for name,rows in {**base,**targets}.items():
        anchor=[obj(r,selected(r)) for r in rows]
        c=spearmanr([o['density'] for o in anchor],[o['proposal'] for o in anchor]).correlation
        coupling[name]=float(c) if np.isfinite(c) else None
    (out/'results.json').write_text(json.dumps(dict(targets=groups,comparisons=effects,
        intervention=intervention,anchor_density_proposal_spearman=coupling),indent=2,allow_nan=False)+'\n')

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none'})
    def save(fig,name):
        for ext in ('png','svg'):
            path=out/(name+'.'+ext)
            fig.savefig(str(path),dpi=300,facecolor='white',bbox_inches='tight')
            if ext=='svg':
                path.write_text('\n'.join(l.rstrip() for l in path.read_text().splitlines())+'\n')
        plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(10,6),sharex=True,constrained_layout=True)
    for label,color,k in zip(LABELS,COLORS,DRIVES):
        j=effects[k]['full']
        for ax,metric,title in zip(axs,('occupancy','norm'),('Occupancy ratio','Occupied-site activation norm ratio')):
            ax.plot(LAYERS,[j[l][metric]['ratio'] for l in LAYERS],marker='o',label=label,color=color)
            ax.axhline(1,color='#999999',lw=.8)
            ax.set_ylabel('Target / source'); ax.set_title(title,loc='left')
    axs[0].legend(frameon=False)
    axs[1].tick_params(axis='x',rotation=30)
    save(fig,'01-layer-occupancy-and-activation')
    fig,ax=plt.subplots(figsize=(7.5,4.5),constrained_layout=True)
    for label,color,rows in [(LABELS[i],COLORS[i],targets[d]) for i,d in enumerate(DRIVES)]+[
            ('Source SE','#574b7d',base['SE']),('Thinned SE','#9478bd',thin['SE'])]:
        pts=[obj(r,selected(r)) for r in rows]
        ax.scatter([x['density'] for x in pts],[x['proposal'] for x in pts],label=label,color=color)
    ax.set(xlabel='LiDAR returns per m³ in anchor cuboid',ylabel='Best proposal 3D IoU')
    ax.legend(frameon=False)
    save(fig,'02-density-vs-proposal')
    fig,axes=plt.subplots(1,2,figsize=(9,4.5),sharey=True,constrained_layout=True)
    for ax,m in zip(axes,('SE','SER')):
        for u,v in zip(base[m],thin[m]):
            ax.plot([0,1],[np.mean([x['iou'] for x in r['proposal']]) for r in (u,v)],marker='o',alpha=.7)
        ax.set_xticks([0,1]); ax.set_xticklabels(['Original','20% retained'])
        ax.set_title(m)
    axes[0].set_ylabel('Frame mean best proposal IoU')
    save(fig,'03-paired-thinning')


if __name__=='__main__':
    main(Path(sys.argv[1]))
