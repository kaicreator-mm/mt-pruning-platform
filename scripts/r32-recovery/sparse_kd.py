"""R32 coarse categorical KD over teacher top-k IDs plus an exact OTHER bucket.
No silent renormalization of teacher top-k; student tail is computed on complement.
Temperature-specific teacher cache is required. Returns summed token loss.
"""
import math
import torch

def coarse_kd(student_logits, teacher_ids, teacher_top_logp, teacher_tail_logp,
              temperature=1.0, reduction="sum"):
    if not math.isfinite(temperature) or temperature<=0:
        raise ValueError("temperature")
    if student_logits.ndim!=2 or teacher_ids.ndim!=2 or teacher_ids.shape!=teacher_top_logp.shape:
        raise ValueError("shape")
    n,v=student_logits.shape
    if n==0 or teacher_ids.shape[0]!=n or teacher_tail_logp.shape!=(n,) or not 0<teacher_ids.shape[1]<v:
        raise ValueError("coverage")
    if teacher_ids.dtype!=torch.long or bool(((teacher_ids<0)|(teacher_ids>=v)).any()):
        raise ValueError("ids")
    if bool((teacher_ids.sort(dim=1).values.diff(dim=1)==0).any()):
        raise ValueError("duplicate ids")
    # Teacher probabilities are frozen; FP32 (FP64 preserved for reference tests).
    dtype=torch.float64 if student_logits.dtype==torch.float64 else torch.float32
    z=student_logits.to(dtype)/temperature
    ids=teacher_ids.to(z.device)
    t=torch.cat((teacher_top_logp.detach().to(device=z.device,dtype=dtype),
                 teacher_tail_logp.detach().to(device=z.device,dtype=dtype)[:,None]),dim=1)
    if bool((~torch.isfinite(z)).any()) or bool(torch.isnan(t).any()) or bool((t>1e-6).any()):
        raise ValueError("nonfinite logits or invalid teacher log-probability")
    prob=t.exp()
    if not bool(torch.allclose(prob.sum(dim=1),torch.ones(n,device=z.device,dtype=dtype),rtol=1e-5,atol=1e-6)):
        raise ValueError("teacher mass not normalized")
    lse=z.logsumexp(dim=1,keepdim=True)
    # Avoid log(1-sum(top probabilities)) cancellation when teacher/student
    # distributions are concentrated. True complement logsumexp, not truncation.
    complement=z.scatter(1,ids,float("-inf"))
    s=torch.cat((z.gather(1,ids)-lse,complement.logsumexp(dim=1,keepdim=True)-lse),dim=1)
    # Use finite replacement for teacher logp at exactly zero mass; 0*log(0)=0.
    safe_t=torch.where(prob>0,t,torch.zeros_like(t))
    terms=prob*(safe_t-s)
    per=terms.sum(dim=1)*(temperature*temperature)
    if not bool(torch.isfinite(per).all()):
        raise ValueError("nonfinite KD")
    if reduction=="none":return per
    if reduction=="sum":return per.sum()
    if reduction=="mean":return per.mean()
    raise ValueError("reduction")

def selftest():
    torch.manual_seed(127)
    t=torch.randn(5,19,dtype=torch.float64)
    s=torch.randn(5,19,dtype=torch.float64,requires_grad=True)
    T=1.7
    tlp=(t/T).log_softmax(1);ids=tlp.topk(4,dim=1).indices
    tp=tlp.exp();mask=torch.ones_like(tp,dtype=torch.bool).scatter(1,ids,False)
    tt=tp.masked_fill(~mask,0).sum(1).log()
    a=coarse_kd(s,ids,tlp.gather(1,ids),tt,T)
    # Independent explicit coarse probability reference.
    sp=(s/T).softmax(1)
    pp=torch.cat((tp.gather(1,ids),tp.masked_fill(~mask,0).sum(1,keepdim=True)),1)
    qq=torch.cat((sp.gather(1,ids),sp.masked_fill(~mask,0).sum(1,keepdim=True)),1)
    b=(pp*(pp.log()-qq.log())).sum()*T*T
    ga=torch.autograd.grad(a,s,retain_graph=True)[0];gb=torch.autograd.grad(b,s)[0]
    assert torch.allclose(a,b,atol=1e-12,rtol=1e-12)
    assert torch.allclose(ga,gb,atol=1e-12,rtol=1e-12)
    full=(tp*(tlp-(s/T).log_softmax(1))).sum()*T*T
    assert 0<=float(a.detach())<=float(full.detach())+1e-12
    extreme=torch.tensor([[0.,-100.,-120.,-140.]],requires_grad=True)
    e=coarse_kd(extreme,torch.tensor([[0,1]]),torch.tensor([[-.69314718,-1.38629436]]),torch.tensor([-1.38629436]))
    e.backward();assert bool(torch.isfinite(extreme.grad).all()) and bool(torch.isfinite(e))
    # Exactly zero tail is supported; invalid mass and duplicate IDs rejected.
    q=coarse_kd(torch.zeros(1,4),torch.tensor([[0,1]]),torch.tensor([[0.,float("-inf")]]),torch.tensor([float("-inf")]))
    assert torch.allclose(q,torch.tensor(math.log(4)))
    for ii,lp,tail in [(torch.tensor([[0,0]]),torch.tensor([[-.69314718,-.69314718]]),torch.tensor([float("-inf")])),
                       (torch.tensor([[0,1]]),torch.tensor([[0.,0.]]),torch.tensor([0.]))]:
        try:coarse_kd(torch.zeros(1,4),ii,lp,tail)
        except ValueError:pass
        else:raise AssertionError("invalid cache accepted")
    print("PASS_COARSE_KD_VALUE_GRADIENT_TAIL_EXTREME_AND_NEGATIVES",float(a.detach()),float(full.detach()),float(e.detach()))

if __name__=="__main__":selftest()
