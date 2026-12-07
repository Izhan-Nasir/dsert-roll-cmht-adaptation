from types import SimpleNamespace
from a5_checks import validate

radar=('vfe_radar','backbone3d_radar','map_to_bev_radar','backbone2d_radar')
hooks=dict(roi=1,fusion=1,gate=1)
zeros=dict(event_before=0,event_after=0)
base=dict(img_backbone=1,thermal_backbone=1)
night=dict(radar_dense=0,**{'radar_sparse_'+str(i):0 for i in range(5)})
dusk=dict(base,**{k:1 for k in radar})
for phase, skip, calls, values, suppressed, passed in [
    (1,False,dusk,{},False,True), (1,False,dict(dusk,**hooks),zeros,False,False),
    (2,False,dict(dusk,**hooks),zeros,False,True),
    (2,False,dict(dusk,**hooks),dict(zeros,event_after=1),False,False),
    (2,False,dusk,{},False,False), (2,True,base,night,True,True),
    (2,True,base,dict(night,event_before=0),True,False),
    (1,False,base,dict(night,radar_dense=1),True,False),
    (1,False,base,{},False,False)]:
    actual=True
    try:
        validate(calls,values,SimpleNamespace(suppress_radar=suppressed),phase,skip)
    except ValueError:
        actual=False
    assert actual==passed
print('PASS: nine phase, event-hook and radar cases')
