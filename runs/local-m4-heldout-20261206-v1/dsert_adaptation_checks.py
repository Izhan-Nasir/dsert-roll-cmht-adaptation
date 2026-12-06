"""Exact-zero and module-execution checks from validated feasibility."""
import torch
from contextlib import ExitStack

def checked_prediction(model,batch,flags):
    calls={}
    zeros={}
    lidar=model.lidar
    fusion=lidar.roi_head.crossattention_head
    def called(key):
        def observe(*_):
            calls[key]=calls.get(key,0)+1
        return observe
    def gate(_,args,out):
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
        stack.callback(fusion.cam_attn.register_forward_hook(gate).remove)
        stack.callback(lidar.backbone2d_radar.fusion.register_forward_pre_hook(dense).remove)
        for idx,part in enumerate(lidar.lidar_radar_union.projector_list):
            stack.callback(part.register_forward_pre_hook(sparse(idx)).remove)
        value,_=model(batch)
        if len(value)!=1:
            raise ValueError("Expected one prediction")
    if calls.get('event_backbone',0) or any(calls.get(k,0)!=1 for k in ('img_backbone','thermal_backbone')):
        raise ValueError('Unexpected camera backbone execution')
    if any(calls.get(k,0)!=int(not flags.suppress_radar)
           for k in ('vfe_radar','backbone3d_radar','map_to_bev_radar','backbone2d_radar')):
        raise ValueError('Unexpected radar backbone execution')
    if zeros.get('event_before')!=0 or zeros.get('event_after')!=0:
        raise ValueError('Event contribution is not exactly zero')
    if flags.suppress_radar and (len([k for k in zeros if k.startswith('radar_')])!=6 or
                                 any(v for k,v in zeros.items() if k.startswith('radar_'))):
        raise ValueError('Radar contribution is not exactly zero')
    return value,dict(module_calls=calls,nonzero_counts=zeros)

