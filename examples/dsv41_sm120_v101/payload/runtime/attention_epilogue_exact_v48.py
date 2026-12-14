"""Experimental storage fusion; keep native weights/LSE and each FP32 rounding."""
import torch
import triton
import triton.language as tl

@triton.jit
def _mul_rn(a,b):
    return tl.inline_asm_elementwise('mul.rn.f32 $0, $1, $2;',constraints='=f,f,f',args=[a,b],dtype=tl.float32,is_pure=True,pack=1)

@triton.jit
def _add_rn(a,b):
    return tl.inline_asm_elementwise('add.rn.f32 $0, $1, $2;',constraints='=f,f,f',args=[a,b],dtype=tl.float32,is_pure=True,pack=1)

@triton.jit
def _scale_output_kernel(X,W,Y,N:tl.constexpr,D:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N
    x=tl.load(X+i,mask=mask,other=0).to(tl.float32)
    w=tl.load(W+i//D,mask=mask,other=0).to(tl.float32)
    tl.store(Y+i,_mul_rn(x,w).to(tl.bfloat16),mask=mask)

@triton.jit
def _merge_output_kernel(X1,X2,W1,W2,TOTAL,Y,N:tl.constexpr,D:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N;row=i//D
    x1=tl.load(X1+i,mask=mask,other=0).to(tl.float32)
    x2=tl.load(X2+i,mask=mask,other=0).to(tl.float32)
    w1=tl.load(W1+row,mask=mask,other=0).to(tl.float32)
    w2=tl.load(W2+row,mask=mask,other=0).to(tl.float32)
    total=tl.load(TOTAL+row,mask=mask,other=1).to(tl.float32)
    # Native Torch materializes both products, then the sum, then division.
    # Explicit RN instructions prevent FMA/reassociation or approximate divide.
    value=tl.div_rn(_add_rn(_mul_rn(w1,x1),_mul_rn(w2,x2)),total)
    tl.store(Y+i,value.to(tl.bfloat16),mask=mask)

def admissible(*xs):
    return all(x.is_cuda and x.is_contiguous() for x in xs)

def merge(out1,lse1,out2,lse2,*,block=1024):
    assert admissible(out1,lse1,out2,lse2)
    assert out1.dtype==out2.dtype==torch.bfloat16 and lse1.dtype==lse2.dtype==torch.float32
    assert out1.shape==out2.shape and lse1.shape==lse2.shape==out1.shape[:-1]
    # Verbatim native weight and LSE computation; only the large output expression changes.
    max_lse=torch.maximum(lse1,lse2)
    w1=torch.where(lse1 > -1e20,torch.exp(lse1-max_lse),torch.zeros_like(lse1))
    w2=torch.where(lse2 > -1e20,torch.exp(lse2-max_lse),torch.zeros_like(lse2))
    total=(w1+w2).clamp(min=1e-20)
    out=torch.empty_like(out1)
    _merge_output_kernel[(triton.cdiv(out.numel(),block),)](out1,out2,w1,w2,total,out,out.numel(),out.shape[-1],block,num_warps=4,enable_fp_fusion=False)
    merged_lse=max_lse+torch.log(total)
    return out,merged_lse

def sink(out,lse,attn_sink,*,block=1024):
    assert admissible(out,lse,attn_sink)
    assert out.dtype==torch.bfloat16 and lse.dtype==torch.float32 and lse.shape==out.shape[:-1]
    sink_lse=attn_sink.view(1,1,-1).expand_as(lse)
    combined_lse=torch.logaddexp(lse,sink_lse)
    w=torch.where(lse > -1e20,torch.exp(lse-combined_lse),torch.zeros_like(lse))
    result=torch.empty_like(out)
    _scale_output_kernel[(triton.cdiv(out.numel(),block),)](out,w,result,out.numel(),out.shape[-1],block,num_warps=4,enable_fp_fusion=False)
    return result,combined_lse
