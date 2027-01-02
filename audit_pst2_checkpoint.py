"""Export anonymous arrays for PST2 validation analysis. No input strings or code names are exported."""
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
    parser.add_argument("output")
    parser.add_argument("--calibration", action="store_true")
    args = parser.parse_args()
    run = args.run
    config = yaml.safe_load((run / "args.yaml").read_text())
    payload = torch.load(run / "inference_weights.bin", map_location="cpu", weights_only=True)
    labels = payload["key"]
    digest = config["expected_lookup_sha256"]
    lookup = PST2Lookup.from_json_file(config["pst2_lookup"], profile="pst2_v2", expected_sha256=digest)
    from histocc.scheme_names import name_key
    names = {name_key(r.name) for r in lookup.records} if config.get("scheme_names") else set()
    fmt = construct_pst2_v2_formatter(slot_capacity=5, block_size=9, target_cols=config["target_cols"])
    def read_split(path):
        return TypedOccupationStore.from_csv(
            str(path), formatter=fmt, map_code_label=labels,
            target_cols=config["target_cols"], profile="pst2_v2", lookup=lookup,
            expected_lookup_sha256=digest)
    if args.calibration:
        import csv
        import hashlib
        import tempfile
        source = Path(config["dataset"]).resolve()
        expected = Path(config["allowed_data_root"]).resolve() / "out/final_training_data.csv"
        if source != expected or hashlib.sha256(source.read_bytes()).hexdigest() != (
                run / "release.sha256").read_text().strip():
            raise ValueError("Calibration needs the unchanged repository release")
        with tempfile.TemporaryDirectory(dir=run) as folder:
            path = Path(folder) / "cal.csv"
            with source.open(encoding="utf-8-sig", newline="") as stream, path.open(
                    "w", encoding="utf8", newline="") as out:
                reader = csv.DictReader(stream)
                writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
                writer.writeheader()
                writer.writerows(r for r in reader if r["split"].strip().lower() in {"cal","calibration"}
                                 and name_key(r["occ1"]) not in names)
            store = read_split(path)
            if not len(store):
                raise ValueError("No calibration holdout in the repository release")
    else:
        store = read_split(run / ("data_val_non_scheme.csv" if names else "data_val.csv"))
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
    import numpy as np
    from histocc.utils.decoder import CompiledPrefixTable, ConstrainedSetDecoder
    zero = config.get("disallow_zero_at_block_start", False)
    decoder = ConstrainedSetDecoder(CompiledPrefixTable.from_lookup(lookup, fmt, strict=True),
        slot_capacity=5, disallow_zero_at_block_start=zero,
        zero_idx=fmt.map_char_idx.get("0") if zero else None)
    tr = TypedOccupationStore.from_csv(str(run / "data_train.csv"), formatter=fmt,
        map_code_label=labels, target_cols=config["target_cols"], profile="pst2_v2",
        lookup=lookup, expected_lookup_sha256=digest)
    freq = np.bincount([i for ids in tr.sparse_flat_ids for i in set(ids)], minlength=len(labels))
    print("train, val, labels",len(tr),len(store),len(labels),flush=True)
    del tr
    def padded(ids):
        return list(ids)+[-1]*(5-len(ids))
    assert store.occupational_loss_mask.all()
    y = np.asarray([padded(row) for row in store.sparse_flat_ids], dtype=np.int32)
    predicted, idx, score = [], [], []
    groups, group_ids = {}, []
    for batch in loader:
        x, m = batch["input_ids"].cuda(), batch["attention_mask"].cuda()
        res = decoder.decode_torch(model,x,m,"cuda",max_num_codes=5)
        predicted.extend(padded([labels[c] for c in row]) for row in res.codes)
        top = res.flat_logits.float().sigmoid().topk(6,dim=1)
        idx.append(top.indices.cpu().numpy())
        score.append(top.values.cpu().numpy())
        for row in batch["input_ids"].numpy():
            group_ids.append(groups.setdefault(row.tobytes(),len(groups)))
    pred = np.asarray(predicted, dtype=np.int32)
    p, rank = np.concatenate(score), np.concatenate(idx).astype(np.int32)
    exact=(np.sort(pred,axis=1)==np.sort(y,axis=1)).all(1)
    print("free exact, empty, top1, max sixth",exact.mean(),(p[:,0]<.5).mean(),
          (rank[:,:1]==y).any(1).mean(),p[:,5].max(),flush=True)
    np.savez_compressed(args.output, run=run.name, split="cal" if args.calibration else "val",
        y=y, pred=pred, p=p, rank=rank,
        groups=np.asarray(group_ids),lang=np.asarray(store.langs),freq=freq)

if __name__ == "__main__":
    main()
