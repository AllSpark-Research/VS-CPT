"""Pure-Python label validation and character-to-token weighting (no model imports)."""
import hashlib
import json
import math
import re
from bisect import bisect_right
from collections import defaultdict

ROLES = {'advance', 'review', 'uncertain'}
BEHAVIORS = {'task_understanding', 'visual_reading', 'knowledge_recall', 'planning_exploration',
             'derivation_calculation', 'conclusion', 'organization', 'uncertain'}
EMPTY_THINK = re.compile(r'<think>\s*</think>\s*')

def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def validate_config(config):
    allowed = {'default_weight', 'role', 'behavior', 'combine', 'uncertain_fallback_weight'}
    if set(config) - allowed:
        raise ValueError(f'Unknown configuration keys: {set(config) - allowed}')
    for key, names in [('role', ROLES), ('behavior', BEHAVIORS)]:
        if set(config.get(key, {})) - names:
            raise ValueError(f'Unknown {key} labels')
    values = [config.get('default_weight', 1), config.get('uncertain_fallback_weight', 1)]
    values += list(config.get('role', {}).values()) + list(config.get('behavior', {}).values())
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('Weights must be finite nonnegative numbers')
    combine = config.get('combine', {})
    if set(combine) - {'multi_behavior', 'role_behavior'}:
        raise ValueError('Unknown combine option')
    if combine.get('multi_behavior', 'mean') not in ('mean', 'max', 'min'):
        raise ValueError('multi_behavior must be mean/max/min')
    if combine.get('role_behavior', 'multiply') != 'multiply':
        raise ValueError('role_behavior currently supports multiply only')
    return config

def segment_weight(segment, annotation, config):
    role, behaviors = segment['role'], segment['behavior']
    if role not in ROLES or not behaviors or set(behaviors) - BEHAVIORS:
        raise ValueError(f'Invalid role/behavior: {role}, {behaviors}')
    if annotation['status'] == 'uncertain_fallback':
        if role != 'uncertain' or set(behaviors) != {'uncertain'}:
            raise ValueError('Fallback annotation must have uncertain role and behavior')
        return float(config.get('uncertain_fallback_weight', 1))
    values = [float(config.get('behavior', {}).get(b, 1)) for b in sorted(set(behaviors))]
    mode = config.get('combine', {}).get('multi_behavior', 'mean')
    behavior = sum(values) / len(values) if mode == 'mean' else (max(values) if mode == 'max' else min(values))
    return float(config.get('role', {}).get(role, 1)) * behavior

def normalize_row(row):
    """Normalize media without losing the text coordinates used by the labeler."""
    label = row['label_record']
    if label['status'] not in ('success', 'uncertain_fallback'):
        raise ValueError('Non-final row in merged dataset')
    by_message = defaultdict(list)
    for annotation in label['annotations']:
        by_message[annotation['message_index']].append(annotation)
    messages, images, contexts = [], [], []
    for index, message in enumerate(row['messages']):
        role, content = message['role'], message['content']
        if 'loss' in message or 'loss_scale' in message:
            raise ValueError('Existing message-level loss weights require an explicit combination policy')
        if role not in ('system', 'user', 'assistant'):
            raise ValueError(f'Unsupported role {role}: must add explicit handling')
        if isinstance(content, str):
            text = content
        else:
            items = []
            for item in content:
                if item['type'] == 'text':
                    items.append(item['text'])
                elif item['type'] == 'image_url' and role == 'user':
                    value = item['image_url']
                    images.append(value['url'] if isinstance(value, dict) else value)
                    items.append('<image>')
                else:
                    raise ValueError(f'Unsupported media in {role}: {item["type"]}')
            # The labeling code joins assistant text blocks with a newline.
            text = ('\n' if role == 'assistant' else '').join(items)
        messages.append({'role': role, 'content': text})
        if role == 'assistant':
            annotations = by_message.pop(index, [])
            contexts.append({'sha256': digest(text), 'length': len(text), 'source_text': text, 'annotations': annotations})
    if by_message:
        raise ValueError('Annotation points to missing/non-assistant message')
    if row.get('images'):
        if images:
            raise ValueError('Images specified both in messages and top-level images')
        images = row['images'] if isinstance(row['images'], list) else [row['images']]
        if any(not isinstance(image, str) for image in images):
            raise ValueError('Top-level images must be path/URL strings')
    if row.get('videos') or row.get('audios'):
        raise ValueError('This image/text labeling dataset loader does not support audio/video')
    return {'messages': messages, 'images': images,
            'rb_labels': json.dumps({'contexts': contexts, 'id': f'{label["source_file"]}:{label["line"]}'},
                                    ensure_ascii=False, separators=(',', ':'))}

def qwen_canonical(text):
    """Mirror Swift 4.4.2 Qwen3_5Template normalization, with retained-character runs."""
    left = len(text) - len(text.lstrip())
    right = len(text.rstrip())
    stripped = text.strip()
    if '</think>' in stripped and '<think>' in stripped:
        before, _, after = stripped.partition('</think>')
        before_end = len(before.rstrip('\n'))
        opening = before[:before_end].rfind('<think>')
        raw_start = opening + len('<think>') if opening >= 0 else 0
        raw_reason = before[raw_start:before_end]
        lead = len(raw_reason) - len(raw_reason.lstrip())
        reason = raw_reason.strip()
        rest_lead = len(after) - len(after.lstrip('\n'))
        rest = after.lstrip('\n')
        canonical = f'<think>\n{reason}\n</think>\n\n{rest}'
        runs = [(len('<think>\n'), left+raw_start+lead, len(reason)),
                (len(canonical)-len(rest),left+len(before)+len('</think>')+rest_lead,len(rest))]
    else:
        canonical = stripped
        runs = [(0,left,max(0,right-left))]
    return canonical, runs

def spans_for_context(text, meta, config):
    source = meta.get('source_text', text)
    if len(source) != meta['length'] or digest(source) != meta['sha256']:
        raise ValueError('Original assistant text/hash mismatch')
    canonical, canonical_runs = qwen_canonical(source)
    if text == source:
        runs = [(0,0,len(source))]
    elif text == canonical:
        runs = canonical_runs
    else:
        match = EMPTY_THINK.match(text)
        rest = text[match.end():] if match else None
        if match and rest == source:
            runs = [(match.end(),0,len(source))]
        elif match and rest == canonical:
            runs = [(new+match.end(),old,length) for new,old,length in canonical_runs]
        else:
            raise ValueError('Assistant text changed beyond known Swift normalization')
    raw_spans = []
    last_end = 0
    for annotation in sorted(meta['annotations'], key=lambda a: a['reasoning_start']):
        start, end = annotation['reasoning_start'], annotation['reasoning_end']
        if not (last_end <= start <= end <= meta['length']):
            raise ValueError('Overlapping/invalid reasoning coordinates')
        reason = source[start:end]
        if digest(reason) != annotation['reasoning_sha256']:
            raise ValueError('Reasoning hash mismatch')
        if annotation['status'] not in ('success', 'uncertain_fallback'):
            raise ValueError('Unresolved annotation')
        cursor = 0
        for segment in annotation['segments']:
            if segment['start'] != cursor or not (cursor < segment['end'] <= len(reason)):
                raise ValueError('Non-contiguous annotation segments')
            raw_spans.append((start+cursor,start+segment['end'],segment_weight(segment,annotation,config)))
            cursor = segment['end']
        if cursor != len(reason):
            raise ValueError('Annotation does not cover reasoning text')
        last_end = end
    spans = []
    for new,old,length in runs:
        for a,b,weight in raw_spans:
            lo,hi=max(old,a),min(old+length,b)
            if hi>lo:spans.append((new+lo-old,new+hi-old,weight))
    return sorted(spans)

def token_weights(text, offsets, spans, config):
    """Character-overlap mean at token boundaries; any empty-think overlap masks token."""
    default = float(config.get('default_weight', 1))
    ends = [end for _, end, _ in spans]
    empty = [(m.start(), m.end()) for m in EMPTY_THINK.finditer(text)]
    empty_ends = [b for _, b in empty]
    weights = []
    for start, end in offsets:
        if not 0 <= start <= end <= len(text):
            raise ValueError('Invalid tokenizer offsets')
        if start == end:
            raise ValueError('Zero-length token offset cannot be aligned safely')
        j = bisect_right(empty_ends, start)
        if j < len(empty) and empty[j][0] < end:
            weights.append(0.0)
            continue
        value = default * (end - start)
        j = bisect_right(ends, start)
        while j < len(spans) and spans[j][0] < end:
            a, b, weight = spans[j]
            value += (min(end, b) - max(start, a)) * (weight - default)
            j += 1
        weights.append(value / (end - start))
    return weights

def group_tokens(token_ids, weights):
    if len(token_ids) != len(weights):
        raise ValueError('Token/weight lengths differ')
    groups, scales = [], []
    for token, weight in zip(token_ids, weights):
        if scales and weight == scales[-1]:
            groups[-1].append(token)
        else:
            groups.append([token]); scales.append(weight)
    return groups, scales
