"""Experimental NoPE reduction over16lanes, two keys per warp lane group.

Preserve16-value local reductions, then pair original lane0/16 halves locally
before the remaining16-lane butterfly. Numerical/compiled ordering requires
operator and model validation; no equivalence or speed claim. RoPE/PV unchanged.
"""
"""Offline shared FP32 KV tiles with original per-head arithmetic.

Each16-token tile is copied into shared memory without changing its FP32
values. QK and explicit PV trees read those values. All referenced KV must
remain immutable during a call, as in the original attention implementation.
Numerical equality and performance require GPU tests; this is not deployed.
"""
import triton
import triton.language as tl
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout
from sglang.kernels.ops.attention import flash_mla_sm120_triton as original
@g.jit
def _probability(p,POSITION:gl.constexpr,GH:gl.constexpr,LV:gl.constexpr):
    LS:gl.constexpr=BlockedLayout([4,1],[1,32],[GH//4,1],[1,0])
    index=gl.full((GH,1),POSITION,gl.int32,layout=LS)
    value=gl.sum(gl.gather(p,index,axis=1),axis=1)
    return gl.convert_layout(value,SliceLayout(1,LV))


@g.jit
def _fill_shared_tile(SN,SR,SV,K8,U8,K16,I,base,tile,length,topk,ps,pb,so,nd,
                      GH:gl.constexpr):
    LQ:gl.constexpr=BlockedLayout([4,1,16],[1,2,16],[GH//4,1,1],[2,1,0])
    LR:gl.constexpr=BlockedLayout([4,1,8],[1,4,8],[GH//4,1,1],[2,1,0])
    # Fill all sixteen independent KV rows across every warp in one pass.
    # Value decoding and every later FP32 arithmetic operation are unchanged.
    KQ:gl.constexpr=BlockedLayout([1,16],[1,32],[GH//4,1],[1,0])
    KR:gl.constexpr=BlockedLayout([1,2],[1,32],[GH//4,1],[1,0])
    t=tile+gl.arange(0,16,layout=SliceLayout(1,KQ))
    ix=gl.load(I+base+t,mask=t<topk,other=-1)
    valid=(t<length)&(ix>=0)
    safe=gl.where(valid,ix,0)
    address=safe.to(gl.int64)*512
    d=gl.arange(0,512,layout=SliceLayout(0,KQ))
    mask=valid[:,None]&(d[None,:]<nd)
    kn=gl.load(K8+address[:,None]+d[None,:].to(gl.int64),mask=mask,other=0.).to(gl.float32)
    # Slots are slow and CUDA lane indices fast in shared memory. This
    # preserves each lane's original D values while changing only storage.
    SN.store(gl.permute(gl.reshape(kn,(16,32,16)),(0,2,1)))
    address=gl.convert_layout(address,SliceLayout(1,KR))
    valid=gl.convert_layout(valid,SliceLayout(1,KR))
    rd=gl.arange(0,64,layout=SliceLayout(0,KR))
    kr=gl.load(K8+address[:,None]+448+rd[None,:].to(gl.int64),mask=valid[:,None],other=0.0).to(gl.float32)
    SR.store(gl.permute(gl.reshape(kr,(16,8,8)),(0,2,1)))
    SV.store(kr)


@g.jit
def _score_shared(SN,SR,I,base,tile,length,topk,qn,qr,
                  QUAD:gl.constexpr,GH:gl.constexpr):
    LQ:gl.constexpr=BlockedLayout([4,1,16],[1,2,16],[GH//4,1,1],[2,1,0])
    LR:gl.constexpr=BlockedLayout([4,1,8],[1,4,8],[GH//4,1,1],[2,1,0])
    LS:gl.constexpr=BlockedLayout([4,1],[1,32],[GH//4,1],[1,0])
    NL:gl.constexpr=SliceLayout(0,BlockedLayout([4,1,16,1],[1,2,1,16],[GH//4,1,1,1],[2,3,1,0]))
    RL:gl.constexpr=SliceLayout(0,BlockedLayout([4,1,8,1],[1,4,1,8],[GH//4,1,1,1],[2,3,1,0]))
    kn=SN.slice(QUAD*4,4).load(NL)
    kn=gl.convert_layout(gl.reshape(gl.permute(kn,(0,2,1)),(4,512)),SliceLayout(0,LQ))
    product=qn[:,None,:]*kn[None,:,:]
    local16=gl.sum(gl.reshape(product,(GH,4,32,16)),axis=3)
    halves=gl.reshape(local16,(GH,4,2,16))
    paired=gl.sum(halves,axis=2)
    sn=gl.sum(paired,axis=2)
    sn=gl.convert_layout(sn,SliceLayout(2,LR))
    kr=SR.slice(QUAD*4,4).load(RL)
    kr=gl.convert_layout(gl.reshape(gl.permute(kr,(0,2,1)),(4,64)),SliceLayout(0,LR))
    score=sn+gl.sum(qr[:,None,:]*kr[None,:,:],axis=2)
    t=tile+QUAD*4+gl.arange(0,4,layout=SliceLayout(0,SliceLayout(2,LR)))
    ix=gl.load(I+base+t,mask=t<topk,other=-1)
    valid=(t<length)&(ix>=0)
    return gl.convert_layout(gl.where(valid[None,:],score,-1e30)*1.4426950408889634,LS)


@g.jit
def _shared_value(SN,SR,POSITION:gl.constexpr,ROPE:gl.constexpr,GH:gl.constexpr,LV:gl.constexpr):
    if ROPE:
        value=SR.slice(POSITION,1).load(LV)
        value=gl.reshape(value,(64,))
    else:
        load_layout:gl.constexpr=SliceLayout(0,BlockedLayout([4,1,16,1],[1,2,1,16],[GH//4,1,1,1],[2,3,1,0]))
        value=SN.slice(POSITION,1).load(load_layout)
        value=gl.reshape(gl.permute(value,(0,2,1)),(512,))
    return gl.convert_layout(value,SliceLayout(0,LV))


@g.jit
def _pv_shared(SN,SR,p,QUAD:gl.constexpr,ROPE:gl.constexpr,GH:gl.constexpr,LV:gl.constexpr):
    p0=_probability(p,QUAD*4,GH,LV);p1=_probability(p,QUAD*4+1,GH,LV)
    p2=_probability(p,QUAD*4+2,GH,LV);p3=_probability(p,QUAD*4+3,GH,LV)
    v2=_shared_value(SN,SR,QUAD*4+2,ROPE,GH,LV)
    v0=_shared_value(SN,SR,QUAD*4,ROPE,GH,LV)
    pair02=gl.fma(p0[:,None],v0[None,:],p2[:,None]*v2[None,:])
    v3=_shared_value(SN,SR,QUAD*4+3,ROPE,GH,LV)
    v1=_shared_value(SN,SR,QUAD*4+1,ROPE,GH,LV)
    pair13=gl.fma(p1[:,None],v1[None,:],p3[:,None]*v3[None,:])
    return pair02+pair13


@g.jit
def _lane16_predecoded_qk_kernel(
    Q_ptr,cache_fp8_ptr,cache_uint8_ptr,cache_bf16_ptr,indices_ptr,topk_len_ptr,O_ptr,LSE_ptr,
    sm_scale:gl.float32,page_size:gl.int32,page_bytes:gl.int64,scale_section_off:gl.int64,
    H:gl.int32,topk:gl.int32,topk_rounded:gl.int32,has_topk_len:gl.constexpr,
    stride_qb:gl.int32,stride_qh:gl.int32,stride_ob:gl.int32,stride_oh:gl.int32,stride_ib:gl.int32,
    NOPE_PAD:gl.constexpr,ROPE_DIM:gl.constexpr,NOPE_DIM_RT:gl.int32,BLOCK_T:gl.constexpr,
    GH:gl.constexpr,
    P_ptr,Alpha_ptr,Sum_ptr,
):
    LQ:gl.constexpr=BlockedLayout([4,1,16],[1,2,16],[GH//4,1,1],[2,1,0])
    LR:gl.constexpr=BlockedLayout([4,1,8],[1,4,8],[GH//4,1,1],[2,1,0])
    LS:gl.constexpr=BlockedLayout([4,1],[1,32],[GH//4,1],[1,0])
    LN:gl.constexpr=BlockedLayout([4,16],[1,32],[GH//4,1],[1,0])
    LV:gl.constexpr=BlockedLayout([4,2],[1,32],[GH//4,1],[1,0])
    QN:gl.constexpr=SliceLayout(1,LQ)
    QR:gl.constexpr=SliceLayout(1,LR)
    gl.static_assert(NOPE_PAD==512 and ROPE_DIM==64)
    shared_n=gl.allocate_shared_memory(gl.float32,(16,16,32),gl.SwizzledSharedLayout(1,1,1,[2,1,0]))
    shared_r=gl.allocate_shared_memory(gl.float32,(16,8,8),gl.SwizzledSharedLayout(1,1,1,[2,0,1]))
    shared_v=gl.allocate_shared_memory(gl.float32,(16,64),gl.SwizzledSharedLayout(1,1,1,[1,0]))
    bid=gl.program_id(0);head_base=gl.program_id(1)*GH
    hn=head_base+gl.arange(0,GH,layout=SliceLayout(1,QN))
    hr=head_base+gl.arange(0,GH,layout=SliceLayout(1,QR))
    dn=gl.arange(0,NOPE_PAD,layout=SliceLayout(0,QN))
    dr=gl.arange(0,ROPE_DIM,layout=SliceLayout(0,QR))
    qn=gl.load(Q_ptr+bid*stride_qb+hn[:,None]*stride_qh+dn[None,:],mask=dn[None,:]<NOPE_DIM_RT,other=0.0).to(gl.float32)*sm_scale
    qr=gl.load(Q_ptr+bid*stride_qb+hr[:,None]*stride_qh+NOPE_DIM_RT+dr[None,:]).to(gl.float32)*sm_scale
    valid_topk=topk
    if has_topk_len:valid_topk=gl.minimum(gl.load(topk_len_ptr+bid).to(gl.int32),topk)
    m=gl.full((GH,),-1e30,gl.float32,layout=SliceLayout(1,LS))
    l=gl.zeros((GH,),gl.float32,layout=SliceLayout(1,LS))
    ts=gl.arange(0,16,layout=SliceLayout(0,LS))
    # Binary integer broadcast is available in this Gluon version.
    gather_ix=(ts%4)[None,:]+gl.zeros((GH,16),gl.int32,layout=LS)
    hp=head_base+gl.arange(0,GH,layout=SliceLayout(1,LS))
    steps=(topk+BLOCK_T-1)//BLOCK_T
    for tile in range(0,topk,BLOCK_T):
        _fill_shared_tile(shared_n,shared_r,shared_v,cache_fp8_ptr,cache_uint8_ptr,cache_bf16_ptr,indices_ptr,bid*stride_ib,tile,valid_topk,topk,page_size,page_bytes,scale_section_off,NOPE_DIM_RT,GH)
        gl.barrier()
        s0=_score_shared(shared_n,shared_r,indices_ptr,bid*stride_ib,tile,valid_topk,topk,qn,qr,0,GH)
        s1=_score_shared(shared_n,shared_r,indices_ptr,bid*stride_ib,tile,valid_topk,topk,qn,qr,1,GH)
        s2=_score_shared(shared_n,shared_r,indices_ptr,bid*stride_ib,tile,valid_topk,topk,qn,qr,2,GH)
        s3=_score_shared(shared_n,shared_r,indices_ptr,bid*stride_ib,tile,valid_topk,topk,qn,qr,3,GH)
        score=gl.where(ts[None,:]<4,gl.gather(s0,gather_ix,axis=1),gl.where(ts[None,:]<8,gl.gather(s1,gather_ix,axis=1),gl.where(ts[None,:]<12,gl.gather(s2,gather_ix,axis=1),gl.gather(s3,gather_ix,axis=1))))
        updated=gl.maximum(m,gl.max(score,axis=1))
        alpha=gl.exp2(m-updated)
        p=gl.exp2(score-updated[:,None])
        indices=gl.load(indices_ptr+bid*stride_ib+tile+ts,mask=tile+ts<topk,other=-1)
        p=gl.where(((tile+ts<valid_topk)&(indices>=0))[None,:],p,0.0)
        l=l*alpha+gl.sum(p,axis=1)
        gl.store(P_ptr+(bid*H+hp[:,None])*topk+tile+ts[None,:],p,mask=tile+ts[None,:]<topk)
        gl.store(Alpha_ptr+(bid*H+hp)*steps+tile//BLOCK_T,alpha)
        m=updated
        gl.barrier()
    gl.store(Sum_ptr+bid*H+hp,l)
    safe_l=gl.where(l>0.0,l,1.0)
    lse=gl.where(l>0.0,m/1.4426950408889634+gl.log(safe_l),float('-inf'))
    hl=head_base+gl.arange(0,GH,layout=SliceLayout(1,LS))
    gl.store(LSE_ptr+bid*H+hl,lse)


@triton.jit
def _predecode_fullkv(K8,U8,K16,Y,N:tl.constexpr,PS:tl.constexpr,PB:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    row=i//512;d=i%512;valid=row<N
    page=row//PS;off=row%PS
    address=page.to(tl.int64)*PB+off.to(tl.int64)*576
    mn=valid&(d<448)
    raw=tl.load(K8+address+d,mask=mn,other=0.).to(tl.float32)
    exponent=tl.load(U8+page.to(tl.int64)*PB+PS*576+off*8+d//64,mask=mn,other=127)
    scale=(exponent.to(tl.int32)<<23).to(tl.float32,bitcast=True)
    nope=raw*scale
    mr=valid&(d>=448)
    rope=tl.load(K16+(address+448)//2+(d-448),mask=mr,other=0.).to(tl.float32)
    tl.store(Y+i,tl.where(d<448,nope,rope),mask=valid)
