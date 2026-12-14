"""Experimental hardware MXFP8 GEMM, preserving K32 scale group boundaries.

Requires exact positive normal power-of-two FP32 scales (validated separately).
No FP8 operand or checkpoint requantization. Keep a separate zero-initialized partial dot for each K32 group, then add to the running FP32 accumulator. Hardware scale placement still needs numerical validation.
This file has no serving dispatch and is not a qualified model optimization.
"""
import triton
import triton.language as tl


@triton.jit
def kernel(A,B,C,AS,BS,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
           AM:tl.constexpr,AK:tl.constexpr,BN:tl.constexpr,BKSTR:tl.constexpr,
           ASM:tl.constexpr,ASK:tl.constexpr,BSN:tl.constexpr,BSK:tl.constexpr,
           BM:tl.constexpr,BNT:tl.constexpr,BKT:tl.constexpr):
    tl.static_assert(BKT==32)
    pm=tl.program_id(0)//tl.cdiv(N,BNT)
    pn=tl.program_id(0)%tl.cdiv(N,BNT)
    mi=pm*BM+tl.arange(0,BM)
    ni=pn*BNT+tl.arange(0,BNT)
    kk=tl.arange(0,BKT)
    sk=tl.arange(0,BKT//32)
    acc=tl.full((BM,BNT),0,tl.float32)
    for k in range(tl.cdiv(K,BKT)):
        ki=k*BKT+kk
        ski=k*(BKT//32)+sk
        a=tl.load(A+mi[:,None]*AM+ki[None,:]*AK,(mi[:,None]<M)&(ki[None,:]<K),other=0.)
        b=tl.load(B+ni[:,None]*BN+ki[None,:]*BKSTR,(ni[:,None]<N)&(ki[None,:]<K),other=0.)
        sa=tl.load(AS+mi[:,None]*ASM+ski[None,:]*ASK,(mi[:,None]<M)&(ski[None,:]<tl.cdiv(K,32)),other=1.)
        sb=tl.load(BS+(ni[:,None]//32)*BSN+ski[None,:]*BSK,(ni[:,None]<N)&(ski[None,:]<tl.cdiv(K,32)),other=1.)
        # Exact only under the independently checked power-of-two contract.
        ea=((sa.to(tl.int32,bitcast=True)>>23)&255).to(tl.uint8)
        eb=((sb.to(tl.int32,bitcast=True)>>23)&255).to(tl.uint8)
        partial=tl.dot_scaled(a,ea,'e4m3',b.T,eb,'e4m3')
        acc=tl.inline_asm_elementwise('add.rn.f32 $0, $1, $2;',constraints='=f,f,f',args=[acc,partial],dtype=tl.float32,is_pure=True,pack=1)
    tl.store(C+mi[:,None]*N+ni[None,:],acc.to(C.dtype.element_ty),(mi[:,None]<M)&(ni[None,:]<N))
