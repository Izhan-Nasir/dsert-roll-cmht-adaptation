from contextlib import ExitStack

import torch


def check(model,batch,flags,phase,native_loss):
    calls={}
    zeros={}
    lidar=model.lidar
    fusion=lidar.roi_head.crossattention_head
    def called(key):
        def observe(*_):
            calls[key]=calls.get(key,0)+1
        return observe
    def gate(_,args,out):
        called('gate')()
        zeros['event_before']=int(torch.count_nonzero(args[0][:,2]))
        zeros['event_after']=int(torch.count_nonzero(out[:,2]))
    def dense(_,args):
        zeros['radar_dense']=int(torch.count_nonzero(args[0][:,:lidar.backbone2d_radar.num_bev_features]))
    def sparse(index):
        def observed(_,args):
            tensor=args[0]
            zeros['radar_sparse_{}'.format(index)]=int(torch.count_nonzero(tensor[:,tensor.shape[1]//2:]))
        return observed
    with ExitStack() as stack:
        for attr in ('img_backbone','thermal_backbone','event_backbone'):
            stack.callback(getattr(model.camera,attr).register_forward_pre_hook(called(attr)).remove)
        for attr in ('vfe_radar','backbone3d_radar','map_to_bev_radar','backbone2d_radar'):
            stack.callback(getattr(lidar,attr).register_forward_pre_hook(called(attr)).remove)
        stack.callback(lidar.roi_head.register_forward_pre_hook(called('roi')).remove)
        stack.callback(fusion.register_forward_pre_hook(called('fusion')).remove)
        stack.callback(fusion.cam_attn.register_forward_hook(gate).remove)
        stack.callback(lidar.backbone2d_radar.fusion.register_forward_pre_hook(dense).remove)
        for idx,part in enumerate(lidar.lidar_radar_union.projector_list):
            stack.callback(part.register_forward_pre_hook(sparse(idx)).remove)
        value=native_loss(model,batch,flags)
    losses=value[1]
    skipped=losses.get('roi_skip_empty',0) or losses.get('roi_skip_unsupported',0)
    validate(calls,zeros,flags,phase,skipped)
    return value,dict(module_calls=calls,nonzero_counts=zeros)


def validate(calls,zeros,flags,phase,skipped):
    if calls.get('event_backbone',0) or any(calls.get(k,0)!=1 for k in ('img_backbone','thermal_backbone')):
        raise ValueError('Unexpected camera backbone execution')
    if any(calls.get(k,0)!=int(not flags.suppress_radar)
           for k in ('vfe_radar','backbone3d_radar','map_to_bev_radar','backbone2d_radar')):
        raise ValueError('Unexpected radar backbone execution')
    expected = int(phase == 2 and not skipped)
    if any(calls.get(k,0)!=expected for k in ('roi','fusion','gate')):
        raise ValueError('Unexpected A5 ROI or camera-hook execution')
    events = {k:v for k,v in zeros.items() if k.startswith('event_')}
    if events != (dict(event_before=0,event_after=0) if expected else {}):
        raise ValueError('Unexpected A5 event feature observations')
    if flags.suppress_radar and (len([k for k in zeros if k.startswith('radar_')])!=6 or
                                 any(v for k,v in zeros.items() if k.startswith('radar_'))):
        raise ValueError('Radar contribution is not exactly zero')
