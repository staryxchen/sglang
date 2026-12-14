"""Lossless native SG CUTLASS/TP8 weights to canonical Cake weights.

No dequantization or weight requantization. Packed FP4 and E4M3 bytes are
permuted; native 32x32 power-of-two FP32 scales become exact UE8M0 bytes.
"""
import torch

def unswizzle(sf, experts, rows, scale_cols):
    assert rows % 128 == 0 and scale_cols % 4 == 0
    raw=sf.contiguous().view(torch.uint8)
    assert raw.numel()==experts*rows*scale_cols
    return (raw.reshape(experts,rows//128,scale_cols//4,32,4,4)
            .permute(0,1,4,3,2,5).contiguous().reshape(experts,rows,scale_cols))

def swap_halves(raw, intermediate):
    assert raw.shape[1]==intermediate*2
    return torch.cat([raw[:,intermediate:],raw[:,:intermediate]],dim=1).contiguous()

def routed(w13,w2,s13,s2,*,experts=48,hidden=5120,intermediate=2304):
    a=w13.detach().contiguous().view(torch.uint8).reshape(experts,2*intermediate,hidden//2)
    b=w2.detach().contiguous().view(torch.uint8).reshape(experts,hidden,intermediate//2)
    sa=unswizzle(s13,experts,2*intermediate,hidden//32)
    sb=unswizzle(s2,experts,hidden,intermediate//32)
    return (swap_halves(a,intermediate),b,swap_halves(sa,intermediate),sb)

def scale_exponents(sf):
    if sf.dtype in (torch.uint8,torch.float8_e8m0fnu):
        raw=sf.contiguous().view(torch.uint8)
        assert torch.all(raw!=255), 'NaN UE8M0 scale'
        return raw
    assert sf.dtype==torch.float32
    bits=sf.contiguous().view(torch.int32)
    exp=(bits>>23)&255
    assert torch.all((bits>0)&((bits&0x7fffff)==0)), 'Scale must be a positive exact power of two'
    assert torch.all((exp>0)&(exp<255)), 'Normal finite scale required'
    return exp.to(torch.uint8)

def shared(w13,w2,s13,s2,*,ranks=8,hidden=5120,intermediate=2304):
    """Inputs have a leading rank dimension from four TP8 all-gathers.

    Each rank owns [gate_i;up_i] rows of W13 and columns of W2. Native
    weight block scales cover32x32; Cake scales cover one output row x32.
    """
    local=intermediate//ranks
    assert intermediate%ranks==0 and local%32==0
    a=w13.contiguous().view(torch.uint8).reshape(ranks,2,local,hidden)
    b=w2.contiguous().view(torch.uint8).reshape(ranks,hidden,local)
    sa=scale_exponents(s13).reshape(ranks,2,local//32,hidden//32)
    sb=scale_exponents(s2).reshape(ranks,hidden//32,local//32)
    full_a=a.permute(1,0,2,3).contiguous().reshape(2*intermediate,hidden)
    full_b=b.permute(1,0,2).contiguous().reshape(hidden,intermediate)
    full_sa=(sa.permute(1,0,2,3).contiguous().reshape(2*intermediate//32,hidden//32)
             .repeat_interleave(32,dim=0).contiguous())
    full_sb=(sb.permute(1,0,2).contiguous().reshape(hidden//32,intermediate//32)
             .repeat_interleave(32,dim=0).contiguous())
    return full_a,full_b,full_sa,full_sb
