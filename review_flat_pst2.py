"""Measure flat-head ranking and threshold sensitivity on a pilot validation split."""
import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from histocc.dataloader import BatchTokenizingCollator, PreparedOccupationDataset, TypedOccupationStore
from histocc.formatter.general_purpose import construct_pst2_v2_formatter
from histocc.model_assets import Seq2SeqMixerOccCANINE, load_tokenizer
from histocc.pst2_lookup import PST2Lookup


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    config = yaml.safe_load((run / "args.yaml").read_text())
    payload = torch.load(run / "inference_weights.bin", map_location="cpu", weights_only=True)
    labels = payload["key"]
    digest = config["expected_lookup_sha256"]
    lookup = PST2Lookup.from_json_file(config["pst2_lookup"], profile="pst2_v2", expected_sha256=digest)
    fmt = construct_pst2_v2_formatter(slot_capacity=5, block_size=9, target_cols=config["target_cols"])
    store = TypedOccupationStore.from_csv(
        str(run / "data_val.csv"), formatter=fmt, map_code_label=labels,
        target_cols=config["target_cols"], profile="pst2_v2", lookup=lookup,
        expected_lookup_sha256=digest)
    tok = load_tokenizer(model_domain="Multilingual_CANINE")
    data = PreparedOccupationDataset(store, fmt, training=False, tokenizer=tok, input_profile="pst2_v2")
    loader = DataLoader(data, batch_size=170, num_workers=2, collate_fn=BatchTokenizingCollator(
        tokenizer=tok, num_classes_flat=len(labels), max_input_len=128, padding="max_length",
        return_tensors="pt"))
    model = Seq2SeqMixerOccCANINE(model_domain="Multilingual_CANINE", num_classes=fmt.num_classes,
                                 num_classes_flat=len(labels),
                                 use_encoder_padding_mask=config.get("use_encoder_padding_mask", False),
                                 enable_abstention_head=config.get("enable_abstention_head", False),
                                 enable_count_head=config.get("enable_count_head", False),
                                 count_num_classes=6 if config.get("enable_count_head") else None)
    model.load_state_dict(payload["model"], strict=True)
    model.cuda().eval()
    levels = (.5, .25, .1, .05, .02, .01, .005, .001)
    totals = torch.zeros((len(levels), 3), device="cuda", dtype=torch.long)
    n = gold_count = top1 = top5 = 0
    maxima = []
    for batch in loader:
        mask = batch["occupational_loss_mask"].bool().cuda()
        gold = batch["targets_linear"].cuda()[mask].bool()
        scores = model.forward_linear(batch["input_ids"].cuda(), batch["attention_mask"].cuda())[mask].float().sigmoid()
        n += len(gold)
        gold_count += gold.sum()
        best = scores.topk(5, dim=1)
        maxima.append(best.values[:, 0])
        hits = gold.gather(1, best.indices)
        top1 += hits[:, 0].sum()
        top5 += hits.sum()
        for i, cutoff in enumerate(levels):
            pred = scores >= cutoff
            totals[i] += torch.stack((pred.sum(), (pred & gold).sum(), (pred == gold).all(1).sum()))
    peaks = torch.cat(maxima)
    print("rows,labels,top1_hit,recall_at_5,median_max,max", n, int(gold_count), float(top1/n),
          float(top5/gold_count), float(peaks.median()), float(peaks.max()))
    print("cutoff mean_count micro_f1 exact")
    for cutoff, (count, tp, exact) in zip(levels, totals.tolist()):
        print(cutoff, count/n, 2*tp/(count+int(gold_count)), exact/n)


if __name__ == "__main__":
    main()
