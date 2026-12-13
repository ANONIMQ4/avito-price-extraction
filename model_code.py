import json
import inspect
import random
from collections import Counter
import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel

def dialog(row):
    text, spans = "", []
    for index, message in enumerate(json.loads(row["payload"])):
        text += "Продавец: " if message["side"] else "Покупатель: "
        start = len(text)
        text += message["text"]
        if message["side"] is False:
            spans.append((start, len(text), index + 1))
        text += "\n"
    return text, spans

def occurrences(text, target, buyer_spans):
    found = []
    if target == "NONE":
        return found
    for left, right, _ in buyer_spans:
        start = left
        while True:
            position = text.find(target, start, right)
            if position < 0:
                break
            found.append((position, position + len(target)))
            start = position + 1
    return found

def prepare(rows, tokenizer, max_length, stride, max_span, training=False):
    features, contexts = [], []
    audit = Counter()
    for row_index, row in enumerate(rows):
        text, buyer_spans = dialog(row)
        contexts.append(text)
        target = row.get("target", "NONE")
        gold_chars = occurrences(text, target, buyer_spans)
        if training and target != "NONE" and not gold_chars:
            audit["positive_rows_without_buyer_substring_skipped"] += 1
            continue
        prompt = "Максимальная цена покупателя. Категория: " + row["vertical"]
        encoded = tokenizer(prompt, text, truncation="only_second", max_length=max_length,
                            stride=stride, return_overflowing_tokens=True, return_offsets_mapping=True)
        row_features, aligned = [], False
        for window_index, ids in enumerate(encoded["input_ids"]):
            offsets = encoded["offset_mapping"][window_index]
            sequences = encoded.sequence_ids(window_index)
            # SentencePiece/byte-level tokens may include preceding whitespace.
            # Normalize character boundaries for exact literal-span decoding.
            offsets = list(offsets)
            for k, ((left, right), sequence) in enumerate(zip(offsets, sequences)):
                if sequence == 1:
                    while left < right and text[left].isspace():
                        left += 1
                    while right > left and text[right - 1].isspace():
                        right -= 1
                    offsets[k] = (left, right)
            owners = [0] * len(ids)
            for token_index, ((left, right), sequence) in enumerate(zip(offsets, sequences)):
                if sequence == 1 and right > left:
                    for msg_left, msg_right, owner in buyer_spans:
                        if msg_left <= left and right <= msg_right:
                            owners[token_index] = owner
                            break
            starts = {left: i for i, (left, right) in enumerate(offsets) if owners[i] and right > left}
            ends = {right: i for i, (left, right) in enumerate(offsets) if owners[i] and right > left}
            gold = [(starts[left], ends[right]) for left, right in gold_chars
                    if left in starts and right in ends and 0 <= ends[right] - starts[left] < max_span
                    and owners[starts[left]] == owners[ends[right]]]
            aligned |= bool(gold)
            row_features.append({"row": row_index, "ids": ids,
                                 "types": encoded["token_type_ids"][window_index] if "token_type_ids" in encoded else [0] * len(ids),
                                 "owners": owners, "offsets": offsets, "gold": gold or [(0, 0)]})
        if training and target != "NONE" and not aligned:
            audit["positive_rows_without_aligned_span_skipped"] += 1
            continue
        if target != "NONE":
            audit["positive_rows"] += 1
            audit["positive_rows_with_decodable_span"] += aligned
        features.extend(row_features)
    audit["windows"] = len(features)
    audit["windows_with_price"] = sum(f["gold"] != [(0, 0)] for f in features)
    return features, contexts, dict(audit)

class SpanModel(nn.Module):
    def __init__(self, path, pretrained=True, amp="none"):
        super().__init__()
        self.amp = amp
        encoder_config = AutoConfig.from_pretrained(path, local_files_only=True)
        if encoder_config.model_type == "modernbert":
            encoder_config.reference_compile = False
        self.encoder = AutoModel.from_pretrained(path, config=encoder_config, local_files_only=True, dtype=torch.float32) if pretrained else AutoModel.from_config(encoder_config)
        self.use_token_types = "token_type_ids" in inspect.signature(self.encoder.forward).parameters and getattr(encoder_config, "type_vocab_size", 0) > 1
        self.dropout = nn.Dropout(.1)
        self.head = nn.Linear(self.encoder.config.hidden_size, 2)

    def forward(self, ids, attention, types, allowed):
        with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16, enabled=self.amp == "bf16" and ids.is_cuda):
            hidden = self.encoder(input_ids=ids, attention_mask=attention, **({"token_type_ids": types} if self.use_token_types else {})).last_hidden_state
            scores = self.head(self.dropout(hidden)).float()
        return scores.masked_fill(~allowed.unsqueeze(-1), -10000.)

def collate(features, pad_id):
    size = max(len(f["ids"]) for f in features)
    ids = torch.full((len(features), size), pad_id, dtype=torch.long)
    types = torch.zeros_like(ids)
    attention = torch.zeros_like(ids)
    allowed = torch.zeros_like(ids, dtype=torch.bool)
    for index, feature in enumerate(features):
        length = len(feature["ids"])
        ids[index, :length] = torch.tensor(feature["ids"])
        types[index, :length] = torch.tensor(feature["types"])
        attention[index, :length] = 1
        allowed[index, :length] = torch.tensor(feature["owners"]) > 0
        allowed[index, 0] = True
    return ids, attention, types, allowed

def batches(features, batch_size, training=False, seed=42):
    indices = list(range(len(features)))
    rng = random.Random(seed)
    if training:
        rng.shuffle(indices)
        # Length bucketing reduces padding, while shuffling batches each epoch.
        indices = [i for start in range(0, len(indices), 1024)
                   for i in sorted(indices[start:start + 1024], key=lambda j: len(features[j]["ids"]))]
    else:
        indices.sort(key=lambda i: len(features[i]["ids"]))
    groups = [indices[start:start + batch_size] for start in range(0, len(indices), batch_size)]
    if training:
        rng.shuffle(groups)
    for indices in groups:
        yield [features[i] for i in indices]

def best_span(scores, feature, max_span):
    length = len(feature["ids"])
    start = np.arange(length)[:, None]
    end = start + np.arange(max_span)[None, :]
    clipped = np.minimum(end, length - 1)
    owners = np.asarray(feature["owners"])
    valid = (end < length) & (owners[:, None] > 0) & (owners[:, None] == owners[clipped])
    pair_scores = scores[:length, 0, None] + scores[clipped, 1]
    pair_scores[~valid] = -np.inf
    position = np.unravel_index(np.argmax(pair_scores), pair_scores.shape)
    left = int(position[0])
    right = left + int(position[1])
    margin = float(pair_scores[position] - scores[0, 0] - scores[0, 1])
    return margin, feature["offsets"][left][0], feature["offsets"][right][1]

@torch.inference_mode()
def infer(model, features, contexts, rows, tokenizer, batch_size, max_span):
    model.eval()
    device = next(model.parameters()).device
    best = [{"text": "NONE", "margin": -1e30} for _ in rows]
    for batch in batches(features, batch_size):
        tensors = [tensor.to(device) for tensor in collate(batch, tokenizer.pad_token_id)]
        scores = model(*tensors).cpu().numpy()
        for feature, values in zip(batch, scores):
            margin, start, end = best_span(values, feature, max_span)
            row_index = feature["row"]
            if margin > best[row_index]["margin"]:
                best[row_index] = {"text": contexts[row_index][start:end].strip(), "margin": margin}
    return best

def predictions(rows, best, thresholds):
    return [b["text"] if b["text"] and b["margin"] >= thresholds.get(r["vertical"], 0.) else "NONE" for r, b in zip(rows, best)]
