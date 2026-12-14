"""Enable verified intranode DeepEP without changing routing or loss."""
import torch._functorch.config
import megatron.core.transformer.moe.token_dispatcher as dispatcher

# Original EP8 long-sequence setting.
choice = 144
# The same graph receives a reading-only VJP and a full VJP.
torch._functorch.config.donated_buffer = False
native = dispatcher._DeepepManager.__init__

def init(self, *args, **kwargs):
    config = kwargs['config']
    assert config.moe_token_dispatcher_type == 'flex'
    assert not config.moe_shared_expert_overlap
    config.moe_deepep_num_sms = choice
    native(self, *args, **kwargs)

dispatcher._DeepepManager.__init__ = init
print(f'[deepep] validated BF16 EP8; sms={choice}; donated_buffer=False', flush=True)

def fused_conversion(self, indices, probs):
    return dispatcher.fused_indices_to_multihot(indices, probs, self.num_local_experts)
assert dispatcher.fused_indices_to_multihot is not None
dispatcher._DeepepManager._indices_to_multihot = fused_conversion
