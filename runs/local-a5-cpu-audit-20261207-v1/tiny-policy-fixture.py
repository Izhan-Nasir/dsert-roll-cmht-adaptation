"""CPU fixture for proposed negative-only masking, not used by training."""
import torch

logits=torch.zeros(4,requires_grad=True)
target=torch.tensor([1.,0.,1.,0.])
known_excluded=torch.tensor([True,True,False,False])
verified_background=torch.tensor([False,True,False,True])
positive=target.eq(1)
negative=target.eq(0)&~known_excluded&verified_background
prob=logits.sigmoid()
loss=(-torch.log(prob[positive])*(1-prob[positive])**2).sum()
loss+=(-torch.log(1-prob[negative])*prob[negative]**2).sum()
(loss/positive.sum().clamp(min=1)).backward()
assert logits.grad[0]==logits.grad[2] and logits.grad[0]!=0
assert logits.grad[1]==0 and logits.grad[3]!=0
assert not (negative&known_excluded).any()
print('PASS: positive precedence, excluded negative has zero gradient, positive normalization retained')
