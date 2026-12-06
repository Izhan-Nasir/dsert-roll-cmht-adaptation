"""Read small numeric NPZ smoke outputs without pickle or detector dependencies."""
import ast, hashlib, math, struct, zipfile

def numeric_npz(path, expected_sha):
    raw=path.read_bytes()
    if len(raw)>2_000_000 or hashlib.sha256(raw).hexdigest()!=expected_sha: raise ValueError('prediction digest mismatch')
    import io
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        allowed={'pred_boxes','pred_scores','pred_labels','rois','roi_scores','roi_labels'}
        if set(z.namelist())!={n+'.npy' for n in allowed}: raise ValueError('unexpected NPZ members')
        out={}
        for name in allowed:
            info=z.getinfo(name+'.npy')
            if info.file_size>1_000_000: raise ValueError('oversized output')
            b=z.read(info); 
            if b[:8]!=b'\x93NUMPY\x01\x00': raise ValueError('unsupported NPY')
            n=struct.unpack('<H',b[8:10])[0]
            if n>4096: raise ValueError('invalid NPY header')
            h=ast.literal_eval(b[10:10+n].decode('latin1').strip()); shape=h['shape']; typ=h['descr']
            if h['fortran_order'] or typ not in ('<f4','<i8') or len(shape)>3: raise ValueError('unsupported array')
            count=math.prod(shape); code='f' if typ=='<f4' else 'q'; size=4 if code=='f' else 8
            if count>100000 or len(b)!=10+n+count*size: raise ValueError('invalid array length')
            values=struct.unpack('<'+str(count)+code,b[10+n:])
            if not all(math.isfinite(v) for v in values): raise ValueError('non-finite output')
            out[name]=(shape,values)
    def objects(boxname,scorename,labelname,roi=False):
        shape,box=out[boxname]; ss,score=out[scorename]; ls,label=out[labelname]
        if len(shape)!=(3 if roi else 2) or shape[-1]!=7 or (roi and shape[0]!=1): raise ValueError('invalid box shape')
        count=shape[-2]
        if math.prod(ss)!=count or math.prod(ls)!=count: raise ValueError('inconsistent output')
        return [{'box':list(box[i*7:i*7+7]),'score':score[i],'label':label[i]} for i in range(count)]
    return {'predictions':objects('pred_boxes','pred_scores','pred_labels'),'proposals':objects('rois','roi_scores','roi_labels',True)}
