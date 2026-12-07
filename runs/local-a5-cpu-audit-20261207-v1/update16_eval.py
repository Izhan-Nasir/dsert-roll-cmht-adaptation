"""Nine-forward update-16 probe. Requires a new, scoped approval receipt."""
import argparse
from pathlib import Path

from tiny import g, measure, DRIVES


def main():
    p=argparse.ArgumentParser()
    for key in ('approval','output','checkpoint'):
        p.add_argument('--'+key,required=True,type=Path)
    args=p.parse_args()
    roster_path=Path(__file__).with_name('tiny-roster.json')
    entries=g.load(roster_path)
    approval=g.load(args.approval)
    assert approval['scope']=='a5_update16_nine_forward' and approval['forwards']==9
    assert approval['seconds']==90 and approval['roster_sha256']==g.digest(roster_path)
    assert len(entries)==9 and {e['drive'] for e in entries}==set(DRIVES)
    verified=g.load(Path(__file__).with_name('update16-verification.json'))
    assert g.digest(args.checkpoint)==verified['sha256']
    assert g.ROOT in args.output.resolve().parents
    g.memory_preflight()
    g.torch.backends.cuda.matmul.allow_tf32=False
    g.torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(mode=0o700)
    datasets={}
    model=g.initialize(args.output,entries[0],datasets)
    optimizer=g.torch.optim.AdamW(g.selected_parameters(model,g.DENSE+g.ROI).values(),lr=g.LR,weight_decay=0)
    # Construct the original identity, independent of the checkpoint.
    identity=dict(roster=entries,limits=dict(updates=32,forwards=146,seconds=300),
                  checkpoint=g.smoke.CKPT,scope='a5_fixed_nine')
    frozen=g.feasibility.target.audit.parity.digest(model.lidar.roi_head.state_dict())
    assert g.restore(args.checkpoint,model,optimizer,identity)==16
    assert g.feasibility.target.audit.parity.digest(model.lidar.roi_head.state_dict())==frozen
    g.emit(args.output/'update16.json',measure(model,entries,datasets))


if __name__=='__main__':
    main()
