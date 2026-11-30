import torch
import time
import sys
import math

def IID_loss(x_out, x_tf_out, lamb=1.0, EPS=sys.float_info.epsilon):
  # has had softmax applied
  if x_out is None:
      return [0.0,0.0]

  #if x_out.ndim > 2:
  #   x_out = torch.flatten(x_out, start_dim=2).permute(0,2,1).flatten(start_ind=0,end_ind=1)
  #   x_tf_out = torch.flatten(x_tf_out, start_dim=2).permute(0,2,1).flatten(start_ind=0,end_ind=1)
  _, k = x_out.size()
 
  loss_lst = []
  loss_nl_lst = [] 
  start_time = time.monotonic()
  p_i_j = compute_joint(x_out, x_tf_out)
  end_time = time.monotonic()

  start_time = time.monotonic()

  p_i = p_i_j.sum(dim=1).view(k, 1).expand(k, k)
  p_j = p_i_j.sum(dim=0).view(1, k).expand(k,
                                           k)  # but should be same, symmetric

  p_i = p_i.contiguous()
  p_j = p_j.contiguous()
  p_i_j = p_i_j.contiguous()


  # avoid NaN losses. Effect will get cancelled out by p_i_j tiny anyway
        
  p_i_j = torch.clamp(p_i_j, min=EPS)
  p_i = torch.clamp(p_i, min=EPS)
  p_j = torch.clamp(p_j, min=EPS)


  loss = - p_i_j * (torch.log(p_i_j) \
                    - lamb * torch.log(p_j) \
                    - lamb * torch.log(p_i))

  loss = loss.sum()

  loss_no_lamb = - p_i_j * (torch.log(p_i_j) \
                            - torch.log(p_j) \
                            - torch.log(p_i))

  p_i = p_i.detach()
  del p_i
  p_j = p_j.detach()
  del p_j
  p_i_j = p_i_j.detach()
  del p_i_j

  loss_no_lamb = loss_no_lamb.sum()
  end_time = time.monotonic()


  return loss, loss_no_lamb



def compute_joint(x_out, x_tf_out):
  # produces variable that requires grad (since args require grad)
  # sum_b x_out[b, i] * x_tf_out[b, j] as a (k, bn) @ (bn, k) product: same result as the former
  # (bn, k, k) broadcast-and-sum without materializing it. fp32 with autocast off: products of
  # softmax outputs (~1/k each) underflow in fp16.

  bn, k = x_out.size()

  with torch.autocast(device_type=x_out.device.type, enabled=False):
    p_i_j = x_out.float().t() @ x_tf_out.float()  # k, k
  p_i_j = (p_i_j + p_i_j.t()) / 2.  # symmetrise
  p_i_j = p_i_j / p_i_j.sum()  # normalise

  return p_i_j


def _iid_loss_value(x_out, x_tf_out, lamb):
  return IID_loss(x_out, x_tf_out, lamb=lamb)[0]


def IID_loss_chunked(x_out, x_tf_out, chunk=100, lamb=1.0):
  """
  Mean IID loss over consecutive chunks of `chunk` rows (the loop the deep-cluster models used inline).
  With gradients enabled each chunk is checkpointed: its k x k intermediates are recomputed in the
  backward pass instead of being kept for all chunks (for tiled encoders, 1000 tiles x 256 pixels =
  2560 chunks per batch). Same value and gradients as the plain loop.
  """
  from torch.utils.checkpoint import checkpoint
  n = x_out.shape[0]
  use_ckpt = torch.is_grad_enabled() and (x_out.requires_grad or x_tf_out.requires_grad)
  loss = 0
  for i in range(0, n, chunk):
    a, b = x_out[i:i + chunk], x_tf_out[i:i + chunk]
    if use_ckpt:
      loss = loss + checkpoint(_iid_loss_value, a, b, lamb, use_reentrant=False)
    else:
      loss = loss + _iid_loss_value(a, b, lamb)
  return loss / int(math.ceil(n / chunk))
