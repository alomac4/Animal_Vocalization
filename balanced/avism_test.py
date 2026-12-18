"""Standalone AVISM COCO evaluation port. Reference https://github.com/ruohaoguo/avis
Uses only local tensor weights, without importing the research repository.
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.swin_transformer import shifted_window_attention
from PIL import Image

ROOT = Path(__file__).resolve().parent / 'work/avism'
DATA = ROOT / 'datasets/test'
W = {}


def lin(x, k):
    return F.linear(x, W[k+'.weight'], W.get(k+'.bias'))


def norm(x, k):
    return F.layer_norm(x, (x.size(-1),), W[k+'.weight'], W[k+'.bias'])


def conv(x, k, stride=1, pad=0):
    return F.conv2d(x, W[k+'.weight'], W.get(k+'.bias'), stride, pad)


def resnet(x):
    def block(x, k, s=1, p=0):
        k = 'backbone.'+k
        x = conv(x, k, s, p)
        k += '.norm.'
        return F.batch_norm(x, W[k+'running_mean'], W[k+'running_var'], W[k+'weight'], W[k+'bias'])
    x = F.max_pool2d(block(x, 'stem.conv1', 2, 3).relu(), 3, 2, 1)
    out = []
    for level, count in enumerate([3, 4, 6, 3], 2):
        for i in range(count):
            k = f'res{level}.{i}.'
            stride = 2 if level > 2 and i == 0 else 1
            skip = block(x, k+'shortcut', stride) if i == 0 else x
            x = block(x, k+'conv1').relu()
            x = block(x, k+'conv2', stride, 1).relu()
            x = (skip + block(x, k+'conv3')).relu()
        out.append(x)
    return out


def swin(x):
    x = norm(conv(x, 'backbone.patch_embed.proj', 4).movedim(1,-1), 'backbone.patch_embed.norm')
    out = []
    for j, depth in enumerate([2, 2, 18, 2]):
        base = f'backbone.layers.{j}.'
        for i in range(depth):
            k = base+f'blocks.{i}.'
            a = k+'attn.'
            bias = W[a+'relative_position_bias_table'][W[a+'relative_position_index'].long()].permute(2,0,1)[None]
            x = x + shifted_window_attention(
                norm(x,k+'norm1'), W[a+'qkv.weight'], W[a+'proj.weight'], bias,
                [12,12], 6*2**j, [6*(i%2)]*2, qkv_bias=W[a+'qkv.bias'],
                proj_bias=W[a+'proj.bias'], training=False)
            x = x + lin(F.gelu(lin(norm(x,k+'norm2'),k+'mlp.fc1')),k+'mlp.fc2')
        out.append(norm(x,f'backbone.norm{j}').movedim(-1,1))
        if j < 3:
            x = torch.cat([x[:,r::2,c::2] for c in range(2) for r in range(2)],-1)
            x = lin(norm(x,base+'downsample.norm'),base+'downsample.reduction')
    return out


def positions(h,w):
    y,x = torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    ref = torch.stack([(x+.5)/w,(y+.5)/h],-1).reshape(-1,2)
    scale = 10000**(torch.arange(64,device='cuda')/64)
    def axis(v,n):
        a = (v.flatten()[:,None]+1)/(n+1e-6)*(2*torch.pi)/scale
        return torch.stack([a.sin(),a.cos()],-1).flatten(1)
    return ref,torch.cat([axis(y,h),axis(x,w)],-1)


def ffn(x,k,n='norm'):
    return norm(x+lin(lin(x,k+'linear1').relu(),k+'linear2'),k+n)


def pixel(features):
    base = 'sem_seg_head.pixel_decoder.'
    def gn(x,k,n):
        return F.group_norm(conv(x,base+k,pad=int(k=='layer_1')),32,
                            W[base+n+'.weight'],W[base+n+'.bias'])
    levels = [gn(x,f'input_proj.{i}.0',f'input_proj.{i}.1') for i,x in enumerate(features[:0:-1])]
    shapes = [x.shape[-2:] for x in levels]
    refs, pos = zip(*(positions(*s) for s in shapes))
    ref = torch.cat(refs)[None,:,None,None,:]
    p = torch.cat([v+W[base+'transformer.level_embed'][i] for i,v in enumerate(pos)])
    x = torch.cat([v.flatten(2).transpose(1,2) for v in levels],1)
    b,t,_ = x.shape
    sizes = [h*w for h,w in shapes]
    for i in range(6):
        k = base+f'transformer.encoder.layers.{i}.'
        a = k+'self_attn.'
        values = lin(x,a+'value_proj').split(sizes,1)
        offsets = lin(x+p,a+'sampling_offsets').view(b,t,8,3,4,2)
        weights = lin(x+p,a+'attention_weights').view(b,t,8,12).softmax(-1).view(b,t,8,3,4)
        acc = 0
        for j,(h,w) in enumerate(shapes):
            loc = ref+offsets[:,:,:,j]/x.new_tensor([w,h])
            grid = (loc*2-1).transpose(1,2).reshape(b*8,t,4,2)
            v = values[j].transpose(1,2).reshape(b*8,32,h,w)
            sample = F.grid_sample(v,grid,align_corners=False).view(b,8,32,t,4)
            acc = acc+(sample*weights[:,:,:,j].transpose(1,2)[:,:,None]).sum(-1)
        x = norm(x+lin(acc.flatten(1,2).transpose(1,2),a+'output_proj'),k+'norm1')
        x = ffn(x,k,'norm2')
    levels = x.split(sizes,1)
    low = levels[-1].transpose(1,2).reshape(b,256,*shapes[-1])
    y = gn(features[0],'adapter_1','adapter_1.norm')
    y = gn(y+F.interpolate(low,y.shape[-2:],mode='bilinear',align_corners=False),'layer_1','layer_1.norm').relu()
    return levels,pos,shapes,conv(y,base+'mask_features'),conv(y,'vita_module.vita_mask_features')

def attend(x,k,mem=None,qpos=0,pos=0,mask=None):
    a = k+('self_attn.' if mem is None else 'multihead_attn.')
    if mem is None:
        mem,pos = x,qpos
    parts = []
    for v,w,b in zip((x+qpos,mem+pos,mem),W[a+'in_proj_weight'].chunk(3),W[a+'in_proj_bias'].chunk(3)):
        parts.append(F.linear(v,w,b).unflatten(-1,(8,32)).transpose(1,2))
    y = F.scaled_dot_product_attention(*parts,attn_mask=mask)
    return norm(x+lin(y.transpose(1,2).flatten(2),a+'out_proj'),k+'norm')


def decode(x,k,i,mem,qp,pos,mask=None):
    x = attend(x,k+f'transformer_cross_attention_layers.{i}.',mem,qp,pos,mask)
    x = attend(x,k+f'transformer_self_attention_layers.{i}.',qpos=qp)
    return ffn(x,k+f'transformer_ffn_layers.{i}.')


def embed(x,k):
    for i in range(3):
        x = lin(x,k+f'mask_embed.layers.{i}')
        if i < 2:
            x = x.relu()
    return x


def frames(features,audio):
    src,pos,shapes,masks,clip = pixel(features)
    k = 'sem_seg_head.predictor.'
    src = [s+W[k+'level_embed.weight'][i] for i,s in enumerate(src)]
    qp = W[k+'query_embed.weight'][None]
    a = lin(audio,k+'av_pre_proj')[:,None]
    av = torch.cat([attend(a,k+f'av_sf.{i}.',s,qp) for i,s in enumerate(src)],-1)
    x = W[k+'query_feat.weight'][None]+lin(av,k+'av_post_proj')
    for i in range(9):
        j = i%3
        logits = torch.einsum('bqc,bchw->bqhw',embed(norm(x,k+'decoder_norm'),k),masks)
        keep = F.interpolate(logits,shapes[j],mode='bilinear',align_corners=False).flatten(2)>=0
        keep = keep | ~keep.any(-1,keepdim=True)
        x = decode(x,k,i,src[j],qp,pos[j],keep[:,None])
    return norm(x,k+'decoder_norm'),clip


def temporal(frame,audio):
    k = 'vita_module.'
    t, nq, _ = frame.shape
    n = (t+5)//6
    length = n*6
    def pad(x):
        return F.pad(x,(0,0,0,0,0,length-t))
    x = pad(lin(frame,k+'input_proj_dec'))
    a = pad(lin(audio,k+'av_proj')[:,None].expand_as(frame))
    invalid = torch.arange(length,device=x.device)>=t
    plain = (~invalid).reshape(n,1,1,6).repeat_interleave(nq,-1)
    shifted = invalid.roll(3).reshape(n,6,1).expand(n,6,6).clone()
    for j in [0,-1]:
        shifted[j] = shifted[j] | shifted[j].T
    shifted[0,:3,3:] = shifted[0,3:,:3] = True
    shifted = -1000.*shifted[:,None].repeat_interleave(nq,2).repeat_interleave(nq,3)
    def window(v,s):
        return v.roll(s,0).reshape(n,6*nq,256)
    for visual in [True,False]:
        for i in range(6):
            s = (i%2)*3
            mask = shifted if s else plain
            if visual:
                y = attend(window(x,s),k+f'enc_self_attn.{i}.',mask=mask)
                y = ffn(y,k+f'enc_ffn.{i}.')
                x = y.reshape(length,nq,256).roll(-s,0)
            else:
                y = attend(window(a,s),k+f'enc_av_cross_attn.{i}.',window(x,s),mask=mask)
                y = ffn(y,k+f'enc_av_ffn.{i}.')
                a = y.reshape(length,nq,256).roll(-s,0)
    mem = (x[:t]+a[:t]).reshape(1,-1,256)
    pos = W[k+'fq_pos.weight'].repeat(t,1)[None]
    x = W[k+'query_feat.weight'][None]
    for i in range(3):
        x = decode(x,k,i,mem,W[k+'query_embed.weight'][None],pos)
    x = norm(x[0],k+'decoder_norm')
    return lin(x,k+'class_embed').softmax(-1)[:,:-1],embed(x,k)


def predict(q,audio,features,h,w):
    scores,emb = temporal(q,audio)
    assert torch.isfinite(scores).all() and torch.isfinite(emb).all()
    # Only compute masks for dog queries in the official top 100.
    top = scores.flatten().topk(100).indices
    ids = top[top%26==13]//26
    if len(ids)==0:
        return [],np.empty((0,len(q),h,w),bool)
    masks = []
    num = den = 0
    for f in features.split(4):
        m = torch.einsum('qc,tchw->qthw',emb[ids],f)
        m = F.interpolate(m,scale_factor=4,mode='bilinear',align_corners=False)[:,:,:h,:w]
        hard = m>0
        num = num+(m.sigmoid()*hard).flatten(1).sum(1)
        den = den+hard.flatten(1).sum(1)
        masks.append(hard.cpu())
    score = scores[ids,13]*num/(den+1e-6)
    print('dog class max',float(scores[:,13].max()),'mask-adjusted best',float(score.max()))
    keep = score>.3
    return list(zip(ids[keep].tolist(),score[keep].tolist())),torch.cat(masks,1)[keep.cpu()].numpy()


@torch.inference_mode()
def run(model,control,smoke,shift=False):
    path = Path.home()/'Downloads'/f'AVISM_{model}_COCO.pth'
    W.clear()
    state = torch.load(path,weights_only=True,mmap=True,map_location='cpu')['model']
    W.update({k:v.cuda() for k,v in state.items()})
    h = 360 if model=='R50' else 448
    w = round(h*16/9)
    fn = resnet if model=='R50' else swin
    mode = 'zero_control' if control else ('shifted' if shift else 'audio')
    out = ROOT/mode/('smoke' if smoke else 'full')/model
    out.mkdir(exist_ok=True,parents=True)
    for folder in sorted((DATA/'JPEGImages').iterdir()):
        paths = sorted(folder.glob('*.jpg'))
        if smoke:
            paths = paths[5:11]
        if control:
            audio = torch.zeros(len(paths),128,device='cuda')
        else:
            audio = torch.from_numpy(np.load(DATA/'FEATAudios'/(folder.name+'.npy'))).float().cuda()
            if smoke:
                audio = audio[5:11]
            if shift:
                audio = audio.roll(len(audio)//2, dims=0)
        assert audio.shape==(len(paths),128) and torch.isfinite(audio).all()
        qs,fs = [],[]
        for i in range(0,len(paths),4):
            rgb = np.stack([np.asarray(Image.open(p).convert('RGB').resize((w,h),Image.Resampling.BILINEAR)) for p in paths[i:i+4]])
            x = torch.tensor(rgb,device='cuda',dtype=torch.float32)
            x = (x-x.new_tensor([123.675,116.28,103.53]))/x.new_tensor([58.395,57.12,57.375])
            x = F.pad(x.permute(0,3,1,2),(0,-w%32,0,-h%32))
            q,f = frames(fn(x),audio[i:i+4])
            qs.append(q)
            fs.append(f)
        tracks,masks = predict(torch.cat(qs),audio,torch.cat(fs),h,w)
        print(model,folder.name,len(paths),tracks,'mask frames',masks.any((2,3)).sum(1))
        np.savez_compressed(out/(folder.name+'.npz'),tracks=np.array(tracks).reshape(-1,2),masks=masks)
        if smoke:
            break


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument('--zero-control',action='store_true')
    controls.add_argument('--shifted',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    for name in ['R50','SwinL']:
        run(name,args.zero_control,args.smoke,args.shifted)


