"""Independent classification suffixes sharing Qwen3.5 hybrid prefix states.

This experiment patches only its own model instance. The deployed service is
unchanged. Multi-token DeltaNet continuation must carry both convolution and
recurrent state; the installed Transformers implementation only does so for
single-token decoding.
"""
import copy
from contextlib import contextmanager
import types
import torch
import torch.nn.functional as F


def continuation_forward(self, hidden_states, cache_params=None, attention_mask=None):
    if cache_params is None or not cache_params.has_previous_state or hidden_states.shape[1] == 1:
        return self._prefix_original_forward(hidden_states, cache_params, attention_mask)
    assert attention_mask is None, "Only unpadded, independent suffixes supported"
    batch_size, seq_len, _ = hidden_states.shape
    previous_conv = cache_params.conv_states[self.layer_idx]
    previous_recurrent = cache_params.recurrent_states[self.layer_idx]
    raw = self.in_proj_qkv(hidden_states).transpose(1, 2)
    k = self.conv_kernel_size
    joined = torch.cat([previous_conv[..., -(k - 1):], raw], dim=-1) if k > 1 else raw
    mixed = F.silu(F.conv1d(joined, self.conv1d.weight, self.conv1d.bias,
                           groups=self.conv1d.groups)).transpose(1, 2)
    cache_params.conv_states[self.layer_idx] = torch.cat([previous_conv, raw], dim=-1)[..., -k:].clone()
    query, key, value = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)
    if self.num_v_heads // self.num_k_heads > 1:
        query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
    beta = self.in_proj_b(hidden_states).sigmoid()
    g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias)
    output, last = self.chunk_gated_delta_rule(query, key, value, g=g, beta=beta,
        initial_state=previous_recurrent, output_final_state=True, use_qk_l2norm_in_kernel=True)
    cache_params.recurrent_states[self.layer_idx] = last
    z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
    output = self.norm(output.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
    return self.out_proj(output.reshape(batch_size, seq_len, -1))


@contextmanager
def enable_continuation(backbone):
    patched = []
    for module in backbone.modules():
        if module.__class__.__name__ == 'Qwen3_5GatedDeltaNet':
            module._prefix_original_forward = module.forward
            module.forward = types.MethodType(continuation_forward, module)
            patched.append(module)
    assert patched
    try:
        yield
    finally:
        for module in patched:
            module.forward = module._prefix_original_forward
            del module._prefix_original_forward


def fork_cache(original):
    result = copy.copy(original)
    # Full-attention update concatenates into new tensors. Distinct lists suffice.
    result.key_cache = list(original.key_cache)
    result.value_cache = list(original.value_cache)
    result.conv_states = [None if v is None else v.clone() for v in original.conv_states]
    result.recurrent_states = [None if v is None else v.clone() for v in original.recurrent_states]
    return result


def cache_bytes(cache):
    return sum(v.numel()*v.element_size() for name in
        ('key_cache','value_cache','conv_states','recurrent_states')
        for v in getattr(cache,name) if v is not None)


def cache_versions(cache):
    # inference_mode tensors have no version counters; compare retained state
    # tensors explicitly in the test instead.
    return [v.clone() for name in ('conv_states','recurrent_states')
            for v in getattr(cache,name) if v is not None]


def assert_cache_unchanged(cache, snapshots):
    now = [v for name in ('conv_states','recurrent_states') for v in getattr(cache,name) if v is not None]
    assert all(torch.equal(a,b) for a,b in zip(now,snapshots)), 'Shared prefix state mutated'


def prepare_branches(model, questions):
    device = next(model.parameters()).device
    branches = [q.branches[0] for q in questions]
    assert all(len(q.branches)==1 for q in questions)
    first = branches[0].inputs['input_ids'][0]
    common = min(b.length for b in branches)
    for b in branches[1:]:
        bad = torch.where(first[:common] != b.inputs['input_ids'][0,:common])[0]
        if len(bad): common = min(common, int(bad[0]))
    common = min(common, min(min(b.candidate_positions) for b in branches))
    assert common > 0
    prepared = []
    for b in branches:
        inputs = {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in b.inputs.items()}
        # Explicit positions are sliced from the identical complete input, so
        # multimodal RoPE offsets cannot drift across cache branches.
        positions,_ = model.backbone.get_rope_index(inputs['input_ids'],
            image_grid_thw=inputs.get('image_grid_thw'), video_grid_thw=inputs.get('video_grid_thw'),
            attention_mask=inputs.get('attention_mask'), mm_token_type_ids=inputs.get('mm_token_type_ids'))
        prepared.append((b,inputs,positions))
    prefix = dict(prepared[0][1])
    for k,v in list(prefix.items()):
        if isinstance(v,torch.Tensor) and v.ndim==2 and v.shape==(1,branches[0].length):
            prefix[k]=v[:,:common]
    prefix['position_ids']=prepared[0][2][...,:common]
    return common,prefix,prepared


def score_suffix(model, item, common, shared):
    branch, inputs, positions = item
    private = fork_cache(shared)
    outputs = model.backbone(input_ids=inputs['input_ids'][:,common:],
        attention_mask=inputs['attention_mask'], position_ids=positions[...,common:],
        past_key_values=private, use_cache=True, return_dict=True)
    return model.head(outputs.last_hidden_state,
        [p-common for p in branch.candidate_positions], branch.decision_position-common)
