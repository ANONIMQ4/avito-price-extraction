"""Offline inference: python predict.py --input test.csv --output answer.csv."""
import argparse
import csv
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer
from model_code import SpanModel, prepare, infer, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, default=Path(__file__).resolve().parent / 'model')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size must be positive')
    if args.output.exists():
        parser.error('Output already exists; choose a different filename')
    torch.set_num_threads(args.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    amp = 'bf16' if device == 'cuda' and torch.cuda.is_bf16_supported() else 'none'
    config = json.loads((args.model_dir / 'inference_config.json').read_text(encoding='utf-8'))
    with args.input.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'chat_id', 'vertical', 'payload'} <= set(reader.fieldnames or []):
            parser.error('Input requires chat_id, vertical, payload')
        rows = list(reader)
    if len({r['chat_id'] for r in rows}) != len(rows):
        parser.error('Input contains duplicate chat_id')
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir / 'tokenizer', local_files_only=True)
    model = SpanModel(args.model_dir / 'config.json', pretrained=False, amp=amp)
    model.load_state_dict(torch.load(args.model_dir / 'best_model.pt', map_location='cpu', weights_only=True))
    model.to(device)
    features, contexts, audit = prepare(rows, tokenizer, config['max_length'], config['stride'], config['max_span'])
    candidates = infer(model, features, contexts, rows, tokenizer, args.batch_size, config['max_span'])
    values = predictions(rows, candidates, config['thresholds'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['chat_id', 'target_price'])
        writer.writerows((r['chat_id'], p) for r, p in zip(rows, values))
    print(json.dumps({'rows': len(rows), 'device': device, 'output': str(args.output), 'audit': audit}))


if __name__ == '__main__':
    main()
