"""Online full-vocabulary JS weighting; no weight renormalization or extra CE division."""
import math
import re
from contextlib import nullcontext
from unittest.mock import patch

import torch
import torch.nn.functional as F
from route_profile import phase

_COMPILED_JS = None


def first_word_ranges(text):
    """Exclude the whole first lexical word of every Unicode sentence/new line."""
    from uniseg.sentencebreak import sentences
    from uniseg.wordbreak import words
    ranges = []
    for line in re.finditer(r'[^\r\n]+', text):
        sentence_offset = line.start()
        for sentence in sentences(line.group()):
            offset = sentence_offset
            for word in words(sentence):
                if any(c.isalnum() for c in word):
                    ranges.append((offset, offset + len(word)))
                    break
                offset += len(word)
            sentence_offset += len(sentence)
    return ranges


def excluded_ranges(text, meta):
    from weight_core import qwen_canonical, EMPTY_THINK
    source = meta['source_text']
    ranges = []
    for annotation in meta['annotations']:
        start, end = annotation['reasoning_start'], annotation['reasoning_end']
        ranges.extend((start + a, start + b) for a, b in first_word_ranges(source[start:end]))
    canonical, canonical_runs = qwen_canonical(source)
    if text == source:
        runs = [(0, 0, len(source))]
    elif text == canonical:
        runs = canonical_runs
    else:
        match = EMPTY_THINK.match(text)
        rest = text[match.end():] if match else None
        if match and rest == source:
            runs = [(match.end(), 0, len(source))]
        elif match and rest == canonical:
            runs = [(a + match.end(), b, n) for a, b, n in canonical_runs]
        else:
            raise ValueError('Unknown assistant normalization; cannot align sentence exclusions')
    result = []
    for new, old, length in runs:
        for a, b in ranges:
            lo, hi = max(old, a), min(old + length, b)
            if hi > lo:
                result.append((new + lo - old, new + hi - old))
    return sorted(result)


def js_values(real, snow):
    lp = F.log_softmax(real.float(), dim=-1)
    lq = F.log_softmax(snow.float(), dim=-1)
    mixture = torch.logaddexp(lp, lq) - math.log(2)
    return 0.5 * ((lp.exp() * (lp - mixture)).sum(-1) + (lq.exp() * (lq - mixture)).sum(-1))


def checked_js(js):
    if not torch.isfinite(js).all() or (js < -1e-5).any() or (js > math.log(2) + 1e-5).any():
        raise ValueError('Invalid full-vocabulary JS')
    return js.clamp_min(0)


@torch.no_grad()
def js_divergence(real, snow):
    if real.shape != snow.shape or real.ndim != 2:
        raise ValueError('JS requires matching [selected targets, full vocabulary] logits')
    return checked_js(js_values(real, snow))


@torch.no_grad()
def js_weights(js, threshold=0.001, temperature=0.01, strength=1.0):
    if not all(math.isfinite(x) for x in (threshold, temperature, strength)):
        raise ValueError('JS settings must be finite')
    if threshold < 0 or temperature <= 0 or strength < 0:
        raise ValueError('Invalid JS threshold/temperature/strength')
    return strength * torch.tanh(torch.relu(js.detach() - threshold) / temperature)


class WeightedMasks:
    def __init__(self, data, image_id, video_id):
        ids, labels, tags = data['input_ids'], data['labels'], data['loss_scale']
        if ids.ndim != 2 or ids.shape != labels.shape or tags.shape != labels.shape:
            raise ValueError('Expected shifted, aligned [batch, sequence] targets/tags')
        valid = labels.ne(-100)
        if (valid & ~(tags.eq(1) | tags.eq(2))).any():
            raise ValueError('Unannotated or invalid training target')
        self.read = (valid & tags.eq(2)).T.unsqueeze(-1)
        self.image = (ids.eq(image_id) | ids.eq(video_id)).T
        self.has_read = bool(self.read.any())
        self.has_image = bool(self.image.any())
        self.has_other = bool((valid & tags.ne(2)).any())
        self.weight = torch.zeros_like(self.read, dtype=torch.float32)
        self.has_weight = False
        self.stats = dict(valid=int(valid.sum()), candidates=int(self.read.sum()), positive=0,
                          weight_sum=0., js_sum=0., bad_forwards=0, original_forwards=0)
        self.has_read = self.has_other = self.has_image = True

    def set_weights(self, weights, js):
        if weights.shape != (int(self.read.sum()),) or weights.requires_grad:
            raise ValueError('Detached candidate weights must match shifted target positions')
        self.weight[self.read] = weights
        self.has_weight = bool((weights > 0).any())
        self.stats.update(positive=int((weights > 0).sum()), weight_sum=float(weights.sum()), js_sum=float(js.sum()))


@torch.no_grad()
def snow_pixels(pixels, vision_config, mean, std, generator=None):
    """RGB white noise at processed resolution; keep patch order/grid and repeat still-image frames.

    Generate at the final resized image resolution (not resize a noisy source
    image). This avoids resize-dependent noise smoothing and any extra CPU PIL I/O.
    """
    c, t, p = vision_config.in_channels, vision_config.temporal_patch_size, vision_config.patch_size
    if c != 3 or pixels.ndim != 2 or pixels.shape[1] != c * t * p * p:
        raise ValueError('Expected Qwen flattened RGB image patches')
    noise = torch.randint(256, (pixels.shape[0], c, 1, p, p), device=pixels.device,
                          dtype=torch.int32, generator=generator).float().div_(255)
    mean = torch.as_tensor(mean, device=pixels.device).view(1, c, 1, 1, 1)
    std = torch.as_tensor(std, device=pixels.device).view(1, c, 1, 1, 1)
    if not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Invalid image processor normalization')
    return ((noise - mean) / std).expand(-1, -1, t, -1, -1).reshape_as(pixels).to(pixels.dtype)


def online_forward(wrapped_model, raw_model, data, masks, *, mean, std,
                   threshold=0.001, temperature=0.01, strength=1., chunk=256,
                   head_chunk=1024, fused=True,
                   rng_context=nullcontext, noise_seed=0):
    """One no-grad snow forward plus one original training forward; reuse original logits."""
    from weighted_shared_replay import routed_stack
    if chunk < 1 or head_chunk < chunk or head_chunk % chunk:
        raise ValueError('Positive JS vocabulary chunk size required')
    lm = raw_model.language_model
    decoder = lm.decoder
    stack, postprocess, head = decoder._checkpointed_forward, lm._postprocess, lm._forward_output_layer
    noise_hidden = None
    captured = 0
    head_calls = 0
    select = masks.read.squeeze(-1)
    if masks.has_image and masks.has_read and strength > 0:
        if data.get('pixel_values_videos') is not None:
            raise ValueError('Online snow control supports image batches only')
        def capture(hidden_states, **kwargs):
            nonlocal noise_hidden, captured
            if hidden_states.shape[:2] != select.shape:
                raise ValueError('Noise hidden-state order does not match target mask')
            noise_hidden = hidden_states[select].detach()
            captured += 1
            return hidden_states.new_zeros(data['labels'].shape)
        # Preserve training RNG; no gradients, no optimizer update, no noise CE.
        with phase('snow_forward'), rng_context(), torch.no_grad():
            noisy = dict(data)
            if data.get('pixel_values') is not None:
                generator = torch.Generator(device=data['pixel_values'].device).manual_seed(noise_seed)
                noisy['pixel_values'] = snow_pixels(data['pixel_values'], raw_model.visual.hf_config.vision_config, mean, std, generator)
            with patch.object(lm, '_postprocess', capture):
                wrapped_model(**noisy)
            del noisy
        if captured != 1 or noise_hidden is None or noise_hidden.requires_grad:
            raise RuntimeError('Expected exactly one detached noise feature capture')
        masks.stats['bad_forwards'] = 1

    def weighted_head(hidden_states, *args, **kwargs):
        nonlocal head_calls, noise_hidden
        global _COMPILED_JS
        with phase('real_head'):
            logits = head(hidden_states, *args, **kwargs)
        head_calls += 1
        if noise_hidden is not None:
            if logits.ndim != 3 or logits.shape[:2] != select.shape:
                raise ValueError('Original logits are not aligned [sequence, batch, vocabulary]')
            positions = select.nonzero(as_tuple=False)
            values = []
            if fused and logits.is_cuda:
                if _COMPILED_JS is None:
                    _COMPILED_JS = torch.compile(js_values, fullgraph=True, dynamic=True)
                kernel = _COMPILED_JS
            else:
                kernel = js_values
            with torch.no_grad():
                for outer in range(0, positions.shape[0], head_chunk):
                    end = min(outer + head_chunk, positions.shape[0])
                    with phase('js_head'):
                        bad = head(noise_hidden[outer:end, None, :].to(hidden_states.dtype), *args, **kwargs)
                    for start in range(outer, end, chunk):
                        stop = min(start + chunk, end)
                        ij = positions[start:stop]
                        with phase('js_distribution'):
                            real = logits[ij[:, 0], ij[:, 1]].detach()
                            values.append(kernel(real, bad[start-outer:stop-outer, 0]))
                        del real
                    del bad
                js = checked_js(torch.cat(values) if values else logits.new_empty(0, dtype=torch.float32))
                masks.set_weights(js_weights(js, threshold, temperature, strength), js)
            noise_hidden = None
        return logits

    def routed(hidden_states, **kwargs):
        return routed_stack(stack, hidden_states, masks, **kwargs)

    with phase('original_forward'), patch.object(decoder, '_checkpointed_forward', routed), patch.object(lm, '_forward_output_layer', weighted_head):
        output = wrapped_model(**data)
    if head_calls != 1 or noise_hidden is not None:
        raise RuntimeError('Expected exactly one original head with all JS weights consumed')
    masks.stats['original_forwards'] = 1
    return output
