"""VS-Jev-2B offline token scoring using the original cached-prefix implementation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'vendor')]


def blocks_from_row(row, media_root):
    """Preserve all image/history inputs; labels only locate annotated trace blocks."""
    def resolve(value):
        path = Path(value.removeprefix('file://'))
        path = path if path.is_absolute() else media_root / path
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path.resolve())

    if 'trace' in row and 'question' in row:
        return [dict(question=row['question'], trace=row['trace'], images=[resolve(p) for p in row.get('images', [])],
                     message_index=None, reasoning_start=0)]
    history, images, blocks = [], [], []
    annotations = {}
    for ann in row.get('label_record', {}).get('annotations', []):
        annotations.setdefault(ann['message_index'], []).append(ann)
    top_images = row.get('images', [])
    top_images = [top_images] if isinstance(top_images, str) else top_images
    images.extend(resolve(p) for p in top_images)
    for i, message in enumerate(row['messages']):
        content = message['content']
        if isinstance(content, str):
            text = content
        else:
            pieces = []
            for item in content:
                if item['type'] == 'text':
                    pieces.append(item['text'])
                elif item['type'] == 'image_url':
                    value = item['image_url']
                    images.append(resolve(value['url'] if isinstance(value, dict) else value))
                else:
                    raise ValueError('Only image/text samples are supported')
            text = ('\n' if message['role'] == 'assistant' else '').join(pieces)
        if message['role'] == 'assistant':
            spans = annotations.get(i, [])
            if not row.get('label_record'):
                spans = [{'reasoning_start': 0, 'reasoning_end': len(text)}]
            for ann in spans:
                a, b = ann['reasoning_start'], ann['reasoning_end']
                trace = text[a:b]
                if 'reasoning_sha256' in ann:
                    assert hashlib.sha256(trace.encode()).hexdigest() == ann['reasoning_sha256']
                if trace:
                    blocks.append(dict(question=json.dumps(history, ensure_ascii=False), trace=trace,
                                       images=list(images), message_index=i, reasoning_start=a))
        history.append({'role': message['role'], 'text': text})
    if not blocks:
        raise ValueError('No reasoning trace found in sample')
    return blocks


def score_block(model, compiler, block, args):
    import torch
    from visual_task import token_question
    from prefix_cache import enable_continuation, prepare_branches
    from prefix_batch import score_batches
    from visual_cache import cached_visual_features

    trace = block['trace']
    enc = compiler.tokenizer(trace, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc['offset_mapping']
    assert offsets and all(0 <= a < b <= len(trace) for a, b in offsets)
    count = min(len(offsets), args.token_limit) if args.token_limit else len(offsets)
    state = {'messages': [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': path}} for path in block['images']] + [
        {'type': 'text', 'text': 'Original VQA question:\n' + block['question'] + '\n\nFull reasoning trace to annotate:\n' + trace}]}]}
    meta = {'trace': trace, 'token_offsets': offsets}
    base, media = compiler._encode_state(state)
    old_encode = compiler._encode_state
    compiler._encode_state = lambda _: (base, media)

    def compile_at(indices):
        return compiler.compile({'group_id': 'vs-cpt', 'request': {
            'state': state, 'questions': {str(i): token_question(meta, i) for i in indices}}}).questions

    probabilities = []
    batch_size = min(args.batch_size, 16 if count < 16384 else 8 if count < 32768 else 4 if count < 65536 else 1)
    self_test_delta = None
    try:
        with torch.inference_mode(), enable_continuation(model.backbone), cached_visual_features(model.backbone, {}, True):
            queries = compile_at(sorted(set([0, count - 1])))
            common, prefix, items = prepare_branches(model, queries)
            shared = model.backbone(**prefix, use_cache=True, return_dict=True).past_key_values
            if args.self_test:
                direct = torch.stack([model(q) for q in queries]).float().softmax(-1)[:, 0]
                cached = score_batches(model, items, common, shared, compiler.tokenizer.pad_token_id, batch_size).float().softmax(-1)[:, 0]
                self_test_delta = float((direct - cached).abs().max())
                assert self_test_delta < 0.04, self_test_delta
            start = 0
            with tqdm(total=count, desc='判断visual_reading', unit='token', leave=False, mininterval=5) as progress:
                while start < count:
                    stop = min(count, start + batch_size)
                    _, _, items = prepare_branches(model, compile_at(range(start, stop)))
                    assert all(torch.equal(inputs['input_ids'][:, :common], prefix['input_ids']) for _, inputs, _ in items)
                    try:
                        logits = score_batches(model, items, common, shared, compiler.tokenizer.pad_token_id, batch_size)
                        probabilities.extend(logits.float().softmax(-1)[:, 0].cpu().tolist())
                    except torch.cuda.OutOfMemoryError:
                        if batch_size == 1:
                            raise
                        del items
                        batch_size = max(1, batch_size // 2)
                        torch.cuda.empty_cache()
                        continue
                    progress.update(stop - start)
                    start = stop
    finally:
        compiler._encode_state = old_encode
    tokens, spans = [], []
    for i, p in enumerate(probabilities):
        a, b = offsets[i]
        visual = p >= args.threshold
        tokens.append(dict(index=i, token_id=enc['input_ids'][i], start=a, end=b, text=trace[a:b], p_visual_reading=p, visual_reading=visual))
        if visual:
            if spans and a <= spans[-1][1]:
                spans[-1][1] = max(b, spans[-1][1])
            else:
                spans.append([a, b])
    return dict(message_index=block['message_index'], reasoning_start=block['reasoning_start'],
                trace_tokens=len(offsets), scored_tokens=count, partial=count < len(offsets),
                visual_reading_spans=spans, tokens=tokens, cached_vs_direct_max_difference=self_test_delta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', type=Path, default=ROOT / 'data/toy100.jsonl')
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/jev_predictions.jsonl')
    ap.add_argument('--model', type=Path, default=ROOT / 'models/Qwen3.5-2B')
    ap.add_argument('--checkpoint', type=Path, default=ROOT / 'models/vs-jev-2b')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--max-length', type=int, default=131072)
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--limit', type=int, default=0, help='0: process every sample')
    ap.add_argument('--token-limit', type=int, default=0, help='0: score every token; nonzero is an explicit smoke test')
    ap.add_argument('--check-data', action='store_true', help='CPU-only structure, image and trace hash validation')
    ap.add_argument('--self-test', action='store_true', help='Compare direct and cached scores for first/last queried tokens')
    args = ap.parse_args()
    if args.batch_size < 1 or args.limit < 0 or args.token_limit < 0 or not 0 <= args.threshold <= 1:
        ap.error('Invalid batch size, limit or threshold')
    if not args.check_data:
        if args.output.exists():
            raise FileExistsError(f'Choose a new --output: {args.output}')
        import torch
        from train.common.model import build_model, build_compiler
        from train.common.runtime import load_trainable
        torch.backends.cuda.enable_cudnn_sdp(False)
        config_path = args.checkpoint / 'config.json'
        cfg = json.loads((config_path if config_path.is_file() else HERE / 'vs_jev_2b.json').read_text())
        cfg.update(model_path=str(args.model.resolve()), device=args.device, gradient_checkpointing=False,
                   deterministic=True, max_length=args.max_length)
        model = build_model(cfg)
        load_trainable(model, args.checkpoint)
        model.eval()
        compiler = build_compiler(cfg)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output = args.output.open('x')
    else:
        output = None
    count, nblocks = 0, 0
    try:
        with args.input.open('rb') as stream, tqdm(total=args.input.stat().st_size, desc='输入样本', unit='B', unit_scale=True) as progress:
            for raw in stream:
                row = json.loads(raw)
                blocks = blocks_from_row(row, args.input.parent)
                count += 1
                nblocks += len(blocks)
                if output:
                    result = dict(sample_index=count - 1, model='VS-Jev-2B', checkpoint_step=1413,
                                  threshold=args.threshold, blocks=[score_block(model, compiler, b, args) for b in blocks])
                    output.write(json.dumps(result, ensure_ascii=False) + '\n')
                    output.flush()
                progress.update(len(raw))
                if args.limit and count >= args.limit:
                    break
    finally:
        if output:
            output.close()
    print(json.dumps(dict(samples=count, blocks=nblocks, check_data_only=args.check_data)))


if __name__ == '__main__':
    main()
