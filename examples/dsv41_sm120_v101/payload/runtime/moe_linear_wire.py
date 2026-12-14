"""Experimental lossless wire layout for native MXFP8 operands and routing.

Scale bytes travel in row-major order, so CP shard lengths need not be multiples
of 128. The native CUTLASS 128x4 scale layout is reconstructed after gathering.
No quantization, routing or floating-point expert arithmetic is performed here.
Not qualified for deployment until GPU operand and full-model gates pass.
"""
import torch
import triton as tr
import triton.language as tl

HIDDEN=5120
SCALE_COLS=160
TOPK=6
BYTES_PER_ROW=5328


@tr.jit
def _sf_offset(row,col):
    return (row//128)*20480+(col//4)*512+(row%32)*16+((row%128)//32)*4+col%4


@tr.jit
def _pack(Q,SF,IDS,W,OUT8,OUT32,M:tl.constexpr,ROW_START:tl.constexpr,B:tl.constexpr):
    pid=tl.program_id(0);lane=tl.arange(0,B)
    NQ:tl.constexpr=M*5120
    NS:tl.constexpr=M*160
    NI:tl.constexpr=M*6
    Q_BLOCKS:tl.constexpr=tr.cdiv(NQ,B)
    S_BLOCKS:tl.constexpr=tr.cdiv(NS,B)
    if pid<Q_BLOCKS:
        j=pid*B+lane
        x=tl.load(Q+j,j<NQ,other=0)
        tl.store(OUT8+j,x,j<NQ)
    elif pid<Q_BLOCKS+S_BLOCKS:
        j=(pid-Q_BLOCKS)*B+lane
        x=tl.load(SF+_sf_offset(j//160,j%160),j<NS,other=0)
        tl.store(OUT8+NQ+j,x,j<NS)
    else:
        j=(pid-Q_BLOCKS-S_BLOCKS)*B+lane
        ids=tl.load(IDS+ROW_START*6+j,j<NI,other=0)
        weights=tl.load(W+ROW_START*6+j,j<NI,other=0)
        tl.store(OUT32+(NQ+NS)//4+j,ids,j<NI)
        tl.store(OUT32+(NQ+NS)//4+NI+j,weights.to(tl.int32,bitcast=True),j<NI)


@tr.jit
def _unpack(IN8,IN32,Q,SF,IDS,W,SHARED,M:tl.constexpr,RANKS:tl.constexpr,B:tl.constexpr):
    pid=tl.program_id(0);lane=tl.arange(0,B)
    GM:tl.constexpr=RANKS*M
    NQ:tl.constexpr=M*5120
    NS:tl.constexpr=M*160
    NI:tl.constexpr=M*6
    PACKET:tl.constexpr=M*5328
    PAD_GM:tl.constexpr=tr.cdiv(GM,128)*128
    Q_BLOCKS:tl.constexpr=tr.cdiv(GM*5120,B)
    S_BLOCKS:tl.constexpr=tr.cdiv(PAD_GM*160,B)
    if pid<Q_BLOCKS:
        j=pid*B+lane
        source=(j//NQ)*PACKET+j%NQ
        x=tl.load(IN8+source,j<GM*5120,other=0)
        tl.store(Q+j,x,j<GM*5120)
    elif pid<Q_BLOCKS+S_BLOCKS:
        j=(pid-Q_BLOCKS)*B+lane
        row=j//160;col=j%160
        source=(row//M)*PACKET+NQ+(row%M)*160+col
        exp=tl.load(IN8+source,row<GM,other=0)
        tl.store(SF+_sf_offset(row,col),exp,j<PAD_GM*160)
        scale=(exp.to(tl.int32)<<23).to(tl.float32,bitcast=True)
        tl.store(SHARED+j,scale,row<GM)
    else:
        j=(pid-Q_BLOCKS-S_BLOCKS)*B+lane
        rank=j//NI;local_j=j%NI
        source=rank*(PACKET//4)+(NQ+NS)//4+local_j
        ids=tl.load(IN32+source,j<GM*6,other=0)
        weights=tl.load(IN32+source+NI,j<GM*6,other=0)
        tl.store(IDS+j,ids,j<GM*6)
        tl.store(W+j,weights.to(tl.float32,bitcast=True),j<GM*6)


def pack(q,sf,ids,weights,row_start=0,block=1024):
    m,k=q.shape
    assert m>0 and k==HIDDEN and q.is_contiguous() and q.element_size()==1
    assert sf.dtype==torch.uint8 and sf.is_contiguous() and sf.numel()==tr.cdiv(m,128)*128*SCALE_COLS
    assert ids.dtype==torch.int32 and weights.dtype==torch.float32
    assert ids.is_contiguous() and weights.is_contiguous() and ids.shape==weights.shape
    assert ids.shape[1]==TOPK and 0<=row_start and row_start+m<=ids.shape[0]
    assert q.device==sf.device==ids.device==weights.device and q.is_cuda
    packet=torch.empty(m*BYTES_PER_ROW,dtype=torch.uint8,device=q.device)
    blocks=tr.cdiv(m*HIDDEN,block)+tr.cdiv(m*SCALE_COLS,block)+tr.cdiv(m*TOPK,block)
    _pack[(blocks,)](q.view(torch.uint8),sf,ids,weights,packet,packet.view(torch.int32),m,row_start,block,num_warps=4)
    return packet


def unpack(received,local_rows,q_dtype=torch.float8_e4m3fn,ranks=4,block=1024):
    m=local_rows;gm=m*ranks
    assert m>0 and ranks>0 and received.dtype==torch.uint8 and received.is_contiguous() and received.is_cuda
    assert received.numel()==gm*BYTES_PER_ROW
    q=torch.empty((gm,HIDDEN),dtype=q_dtype,device=received.device)
    assert q.element_size()==1
    sf=torch.empty(tr.cdiv(gm,128)*128*SCALE_COLS,dtype=torch.uint8,device=received.device)
    ids=torch.empty((gm,TOPK),dtype=torch.int32,device=received.device)
    weights=torch.empty((gm,TOPK),dtype=torch.float32,device=received.device)
    shared=torch.empty((gm,SCALE_COLS),dtype=torch.float32,device=received.device)
    blocks=tr.cdiv(gm*HIDDEN,block)+tr.cdiv(sf.numel(),block)+tr.cdiv(gm*TOPK,block)
    _unpack[(blocks,)](received,received.view(torch.int32),q.view(torch.uint8),sf,ids,weights,shared,m,ranks,block,num_warps=4)
    return q,sf,ids,weights,shared
