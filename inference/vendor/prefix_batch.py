"""Batch independent decision suffixes over one read-only hybrid prefix cache."""
import copy
import math
import torch


def fork_batch_cache(shared, batch_size):
    private = copy.copy(shared)
    # Attention updates use torch.cat (new tensors), so read-only expanded KV
    # views are safe. Recurrent/conv states must be independent writable storage.
    for name in ('key_cache', 'value_cache'):
        setattr(private, name, [None if v is None else v.expand(batch_size, *v.shape[1:])
                              for v in getattr(shared, name)])
    for name in ('conv_states', 'recurrent_states'):
        setattr(private, name, [None if v is None else v.repeat(batch_size, *([1]*(v.ndim-1)))
                              for v in getattr(shared, name)])
    return private


def score_batch(model, items, common, shared, pad_token_id):
    assert items
    device=next(model.parameters()).device
    bsz=len(items)
    lengths=[item[0].length-common for item in items]
    # Right padding is strictly after each decision. It cannot affect the causal
    # decision/candidate states. Padding-produced cache states are discarded.
    width=math.ceil(max(lengths)/64)*64
    ids=torch.full((bsz,width),pad_token_id,dtype=torch.long,device=device)
    mask=torch.zeros((bsz,common+width),dtype=torch.long,device=device)
    mask[:,:common]=1
    positions=torch.zeros((items[0][2].shape[0],bsz,width),dtype=torch.long,device=device)
    candidates=[];decisions=[]
    for j,(branch,inputs,pos) in enumerate(items):
        n=lengths[j]
        ids[j,:n]=inputs['input_ids'][0,common:]
        mask[j,common:common+n]=1
        positions[:,j,:n]=pos[:,0,common:]
        if n<width:
            positions[:,j,n:]=pos[:,0,-1:]+torch.arange(1,width-n+1,device=device)[None,:]
        candidates.append([p-common for p in branch.candidate_positions])
        decisions.append(branch.decision_position-common)
    private=fork_batch_cache(shared,bsz)
    hidden=model.backbone(input_ids=ids,attention_mask=mask,position_ids=positions,
        past_key_values=private,use_cache=True,return_dict=True).last_hidden_state
    rows=torch.arange(bsz,device=device)
    cpos=torch.tensor(candidates,device=device)
    dpos=torch.tensor(decisions,device=device)
    d=model.head.decision(hidden[rows,dpos].float())
    c=model.head.candidate(hidden[rows[:,None],cpos].float())
    return (c*d[:,None,:]).sum(-1)/model.head.scale


def score_batches(model, items, common, shared, pad_token_id, batch_size):
    return torch.cat([score_batch(model,items[start:start+batch_size],common,shared,pad_token_id)
                      for start in range(0,len(items),batch_size)],dim=0)
