"""Publication panels assembled from the sealed estimates and intervals."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BLUE, GREEN, VIOLET, GRAY = '#205b91','#137d62','#8d4c8a','#687487'
LABELS = ['Dusk clear','Night rain 0','Night rain 1','Night rain 2','Equal-drive mean']


def style(ax, title, xlabel):
    ax.set_title(title,loc='left',fontweight='bold',pad=10)
    ax.set_xlabel(xlabel)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x',color='#e1e6ec')
    ax.set_axisbelow(True)


def dot(ax,y,x,bounds,color,marker='o'):
    ax.hlines(y,*bounds,color=color,lw=1.7)
    ax.plot(bounds,[y,y],'|',color=color,ms=7)
    ax.plot(x,y,marker,color=color,ms=5)


def save(fig,out,name):
    for ext in ('png','svg','pdf'):
        path=out/(name+'.'+ext)
        fig.savefig(str(path),dpi=320,facecolor='white')
        if ext=='svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)


def main(results,out):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','pdf.fonttype':42})
    out.mkdir()
    data=json.loads(results.read_text())
    base=data['baseline_intervals']
    rows=data['primary']
    ids=np.arange(len(rows))
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),constrained_layout=True)
    fig.suptitle('A  |  Frozen transfer and source modality ablation',fontsize=15,fontweight='bold')
    ax=axes[0]
    style(ax,'Source Vehicle 3D AP','AP at IoU 0.50')
    for i,m in enumerate(('S5','SE','SER')):
        dot(ax,i,base[m]['estimate'],base[m]['ci95'],BLUE)
    ax.set_yticks(range(3)); ax.set_yticklabels(['S5 · all inputs','SE · events off','SER · events and radar off'])
    ax.invert_yaxis()
    ax=axes[1]
    style(ax,'Cross-dataset transfer loss','S5 AP − frozen target AP (points)')
    ax.axvline(0,color=GRAY,lw=1)
    for i,row in enumerate(rows):
        dot(ax,i,row['degradation'],row['degradation_ci'],GRAY if i<4 else BLUE)
    ax.set_yticks(ids); ax.set_yticklabels(LABELS); ax.invert_yaxis()
    save(fig,out,'panel-A-transfer')

    fig,axes=plt.subplots(1,3,figsize=(14,4.8),sharey=True,constrained_layout=True)
    fig.suptitle('B  |  Adaptation recovery on the held-out drives',fontsize=15,fontweight='bold')
    for ax,metric,title,xlabel in zip(axes,('recovery','gap','difference'),
            ('Absolute recovery','Remaining gap to S5','Direct paired comparison'),
            ('Adapted AP − frozen AP (points)','S5 AP − adapted AP (points)','A3 AP − A4 AP (points)')):
        style(ax,title,xlabel)
        ax.axvline(0,color=GRAY,lw=1)
        methods=(('',VIOLET,'o',0),) if metric=='difference' else (
            ('A3_',BLUE,'o',-.14),('A4_',GREEN,'s',.14))
        for prefix,color,marker,offset in methods:
            key=prefix+metric
            for i,row in enumerate(rows):
                dot(ax,i+offset,row[key],row[key+'_ci']['interval'],color,marker)
    axes[0].set_yticks(ids); axes[0].set_yticklabels(LABELS); axes[0].invert_yaxis()
    axes[0].plot([],[],'o',color=BLUE,label='A3 selective fine-tuning')
    axes[0].plot([],[],'s',color=GREEN,label='A4 LoRA')
    axes[0].legend(frameon=False,loc='best')
    save(fig,out,'panel-B-recovery')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
