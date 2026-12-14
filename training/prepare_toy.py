"""Materialize the original split with image paths local to this checkout."""
import argparse
import json
from pathlib import Path
import random

DATA = Path(__file__).resolve().parents[1] / 'data'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New or empty directory for train90.jsonl and val10.jsonl')
    output = parser.parse_args().output
    rows = [json.loads(line) for line in (DATA / 'toy100.jsonl').read_text().splitlines()]
    if len(rows) != 100:
        raise ValueError('Expected 100 samples')
    for row in rows:
        for message in row['messages']:
            for item in message['content']:
                if item['type'] == 'image_url':
                    image = (DATA / item['image_url']['url']).resolve(strict=True)
                    item['image_url']['url'] = str(image)
    order = list(range(len(rows)))
    random.Random(20261211).shuffle(order)
    validation = set(order[:10])
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f'Choose an empty split directory: {output}')
    with (output / 'train90.jsonl').open('x') as train, (output / 'val10.jsonl').open('x') as val:
        for index, row in enumerate(rows):
            stream = val if index in validation else train
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
