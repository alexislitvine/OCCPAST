"""Build a train-only, separately sampled dictionary from the pinned PST2 scheme."""
import csv
import hashlib
import io
from dataclasses import replace
import json
import os
from collections import Counter
from pathlib import Path

from .input_profiles import make_grouping_key, normalize_input_text


def name_key(text):
    return make_grouping_key(normalize_input_text(text, profile="pst2_v2"))[1]


def name_rows(lookup, known, heldout, labels):
    if not heldout or not known:
        raise ValueError("Scheme names need the training and held-out collision maps")
    langs = sorted({lang for lang, _ in known if lang != "unk"})
    names = Counter(name_key(r.name) for r in lookup.records)
    existing = {}
    for (lang,title),targets in known.items():
        existing.setdefault((lang,name_key(title)),set()).update(targets)
    for r in lookup.records:
        name = r.name.strip()
        k = name_key(name)
        if labels[r.machine_code] != r.index:
            raise ValueError("Scheme label index mismatch")
        for lang in langs:
            previous = existing.get((lang,k))
            if not k or not any(ch.isalpha() for ch in k):
                reason = "empty_or_nonlexical"
            elif names[k] != 1:
                reason = "ambiguous_name"
            elif len(normalize_input_text(name,profile="pst2_v2"))+len(lang)+3 > 128:
                reason = "overlength"
            elif previous:
                reason = "already_present" if previous == {r.machine_code} else "label_conflict"
            else:
                reason = "added"
            yield r, lang, reason


LOCALIZED_SHA = "be111e76772623d4909c9291973e7d8900d4134142f5dedb0cddafc4633c03a7"
EXPERIMENT_C_SHA = "7eefa2b6d22b939e1354d873d2c15f466370cdda4e08a532af6f094b6cdb46f9"
LANGS = frozenset("en fr es de it nl zh ja sv da pl ru".split())


def localized_rows(path, lookup, known, heldout, labels):
    """Use only this release's native names. No fallback into missing languages."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCALIZED_SHA:
        raise ValueError("Unpinned localized scheme")
    if not known or not heldout:
        raise ValueError("Missing training or holdout guards")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf8"), newline="")))
    seen = set()
    counts = Counter()
    for row in rows:
        lang, uid = row["lang"], row["uuid"]
        r = lookup.by_uuid[uid]
        if (lang not in LANGS or (lang, uid) in seen or row["code"] != r.exact_code
                or labels[r.machine_code] != r.index
                or (lang == "en" and row["name"].strip() != r.name.strip())):
            raise ValueError(f"Inconsistent scheme entry {lang} {uid}")
        seen.add((lang, uid))
        counts[lang, name_key(row["name"])] += 1
    if len(seen) != len(LANGS) * len(lookup.records):
        raise ValueError("Incomplete localized scheme")
    blocked = {name_key(t) for _, t in heldout}
    existing = {}
    for (lang, title), targets in known.items():
        existing.setdefault((lang, name_key(title)), set()).update(targets)
    for row in rows:
        lang = row["lang"]
        r = replace(lookup.by_uuid[row["uuid"]], name=row["name"].strip())
        k = name_key(r.name)
        previous = existing.get((lang, k))
        if row["status"] != "candidate":
            reason = "withheld_" + row["status"]
        elif not any(ch.isalpha() for ch in k):
            reason = "empty_or_nonlexical"
        elif counts[lang, k] != 1:
            reason = "ambiguous_name"
        elif k in blocked:
            reason = "heldout"
        elif len(normalize_input_text(r.name, profile="pst2_v2")) + len(lang) + 3 > 128:
            reason = "overlength"
        elif previous:
            reason = "already_present" if previous == {r.machine_code} else "label_conflict"
        else:
            reason = "added"
        yield r, lang, reason


def experimental_rows(path, dataset, lookup, known, heldout, labels):
    """Check the authorized pilot against the actual release and split guards."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPERIMENT_C_SHA:
        raise ValueError("Unpinned experiment C pool")
    data = json.loads(raw)
    pins = data["sources"]
    with Path(dataset).open("rb") as src:
        digest = hashlib.sha256()
        for chunk in iter(lambda: src.read(1048576), b""):
            digest.update(chunk)
    if (data["scope"] != "pst2_experiment_c_only" or not known or not heldout
            or digest.hexdigest() != pins["out/final_training_data.csv"]
            or lookup.sha256 != pins["PST2_Code_Lookup.json"]
            or LOCALIZED_SHA != pins["scheme_names/names.csv"]):
        raise ValueError("Experiment C release or split mismatch")
    blocked = {name_key(t) for _, t in heldout}
    blocked.update(name_key(t) for _, t in known)
    for item in data["rows"]:
        r = lookup.by_curie[item["curie"]]
        lang, title = item["lang"], item["title"]
        k = name_key(title)
        if not k or k in blocked or labels[r.machine_code] != r.index:
            raise ValueError(f"Unsafe rare title {item['source_id']} {lang}")
        blocked.add(k)
        yield dict(occ1=title, lang=lang, RowID="rare_"+item["parent_candidate"]+"_"+lang,
                   family_id=item["family_id"], parent_string_id=item["source_id"],
                   curies=r.curie, source_dataset="pst2_rare_c", source_origin="synthetic",
                   split="train", pst2_1=r.machine_code, sparse_flat_ids=str(r.index),
                   occupational_loss_mask=1, distinct_count=1, disposition="valid")


def prepare_name_training(folder, lookup, known, heldout, labels, localized=None,
                          rare_pool=None, dataset=None):
    folder = Path(folder)
    counts = Counter()
    uuids = set()
    temp = folder/"train_names.tmp"
    with (folder/"data_train.csv").open(encoding="utf-8-sig",newline="") as src, \
            temp.open("w",encoding="utf8",newline="") as out, \
            (folder/"scheme_name_audit.csv").open("w",encoding="utf8",newline="") as log:
        reader = csv.DictReader(src)
        fields = list(dict.fromkeys(reader.fieldnames + ["source_dataset","family_id","source_origin"]))
        writer = csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        writer.writerows(reader)
        audit = csv.writer(log)
        audit.writerow(["uuid","name","lang","decision"])
        choices = (localized_rows(localized, lookup, known, heldout, labels) if localized
                   else name_rows(lookup, known, heldout, labels))
        for r, lang, reason in choices:
            counts[reason]+=1
            audit.writerow([r.uuid,r.name,lang,reason])
            if reason != "added":
                continue
            uuids.add(r.uuid)
            family = "scheme_"+r.uuid
            row = dict(occ1=r.name.strip(), lang=lang, RowID=family+"_"+lang,
                       family_id=family, parent_string_id=family, curies=r.curie,
                       source_dataset="pst2_scheme_name", source_origin="scheme_name",
                       split="train", pst2_1=r.machine_code, sparse_flat_ids=str(r.index),
                       occupational_loss_mask=1, distinct_count=1, disposition="valid")
            writer.writerow({k:v for k,v in row.items() if k in fields})
        if rare_pool:
            if not localized:
                raise ValueError("Experiment C requires localized names")
            rare = list(experimental_rows(rare_pool, dataset, lookup, known, heldout, labels))
            for row in rare:
                writer.writerow({k:v for k,v in row.items() if k in fields})
            print("Experiment C synthetic singletons", len(rare), "SHA256", EXPERIMENT_C_SHA, flush=True)
    if not uuids:
        raise ValueError("No eligible scheme titles")
    os.replace(temp,folder/"data_train_names.csv")
    # Keep the original English exclusion panel for matched comparisons.
    # Localized rows matching ANY held-out title were already blocked above.
    keys = {name_key(r.name) for r in lookup.records}
    removed = 0
    with (folder/"data_val.csv").open(encoding="utf-8-sig",newline="") as src, \
            (folder/"data_val_non_scheme.csv").open("w",encoding="utf8",newline="") as out:
        reader=csv.DictReader(src)
        writer=csv.DictWriter(out,fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if name_key(row["occ1"]) in keys:
                removed += 1
            else:
                writer.writerow(row)
    (folder/"scheme_exclusions.json").write_text(json.dumps(sorted(keys),ensure_ascii=False),encoding="utf8")
    print("Excluded exact scheme strings from validation:",removed,flush=True)
    print("Scheme title decisions",json.dumps(counts), "added UUIDs",len(uuids),flush=True)
