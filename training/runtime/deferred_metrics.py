"""Defer detached logging collectives; leave training loss/count untouched."""
import torch
import torch.distributed as dist


class DeferredLossMetrics:
    def __init__(self):
        self.records = []

    def loss(self, output_tensor, *, labels, loss_scale=None, channels=None,
             packed_seq_params=None):
        if loss_scale is not None:
            raise ValueError('Online JS expects unweighted full-text CE for the LLM')
        losses = output_tensor.float()
        loss_mask = labels != -100
        loss = torch.cat([torch.sum(losses * loss_mask).view(1), loss_mask.sum().view(1)])
        reporting_loss = loss.detach().clone()
        self.records.append(reporting_loss)
        return loss[0].clone(), loss[1].detach().clone().to(torch.int), {'loss': reporting_loss}

    def flush(self, group, expected):
        if len(self.records) != expected:
            raise RuntimeError(f'Expected {expected} logging records, got {len(self.records)}')
        # Reduce all microbatch metrics together, retaining the native per-microbatch
        # results and references consumed by Megatron's metric aggregation.
        packed = torch.stack(self.records)
        dist.all_reduce(packed, group=group)
        torch._foreach_copy_(self.records, list(packed.unbind()))
        self.records.clear()
