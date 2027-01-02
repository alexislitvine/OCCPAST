"""Build a human review queue from a repository release. Never write training rows."""
import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def key(value):
    return " ".join(unicodedata.normalize("NFKC",value).casefold().split())


def run(repo, dest):
    release = repo/"out"/"final_training_data.csv"
    with (repo/"out"/"manifest.json").open(encoding="utf8") as stream:
        if not json.load(stream)["release_eligible"]:
            raise ValueError("Use an eligible repository release")
    with (repo/"PST2_Code_Lookup.json").open(encoding="utf8") as stream:
        scheme = json.load(stream)
    with (repo/"pst2.csv").open(encoding="utf-8-sig",newline="") as stream:
        tree = {r["value"]:r for r in csv.DictReader(stream)}
    if set(tree)!=set(scheme):
        raise ValueError("Scheme and lookup UUID sets differ")
    parents={r['parent'] for r in tree.values()}
    counts, singles, support = Counter(), Counter(), Counter()
    families, languages, seeds = (defaultdict(set) for _ in range(3))
    occupied, evidence, examples = set(), defaultdict(set), {}
    with release.open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            split, lang = row["split"], row["lang"]
            text = key(row["occ1"]) if lang=="en" else ""
            if text:
                occupied.add(text)
            if split not in {"train","val"}:
                continue
            ids = {v.removeprefix("pst2:") for v in row["curies"].split(";") if v}
            if not ids or not ids.issubset(scheme):
                raise ValueError("Check UUIDs in release")
            if split=="val":
                support.update(ids)
                continue
            counts.update(ids)
            for code in ids:
                families[code].add(row["family_id"])
                languages[code].add(lang)
            if len(ids)!=1:
                continue
            code = next(iter(ids))
            singles[code]+=1
            if (not text or row["approval_state"]!="approved" or row["synthetic_combination"]!="0"
                    or row["rollup_lift"] not in {"0","false","False"} or not row["family_id"]):
                continue
            seeds[code].add(text)
            evidence[text].add(code)
            examples[code,text] = (row["family_id"],row["output_id"],row["occ1"])
    dest.mkdir(exist_ok=True,parents=True)
    def write(name,fields,rows):
        with (dest/name).open("w",encoding="utf-8-sig",newline="") as stream:
            w=csv.writer(stream)
            w.writerow(fields)
            w.writerows(rows)
    def summary(c):
        return [c,scheme[c]["name"],counts[c],len(families[c]),singles[c],len(languages[c]),len(seeds[c]),"parent" if c in parents else "leaf"]
    header=["uuid","scheme_name","train_rows","train_families","singleton_rows","languages","english_seed_strings","node_type"]
    write("coverage.csv",header+["validation_rows"],[summary(c)+[support[c]] for c in scheme])
    write("no_training_support.csv",header+["validation_rows"],
          [summary(c)+[support[c]] for c in scheme if not counts[c] and support[c]])
    write("review_priorities.csv",header+["suggested_review"],
          [summary(c)+["Find an independently attested singleton" if not singles[c] else
                       "Find independent examples" if len(families[c])<3 else "Check for additional title variants"]
           for c in sorted(counts,key=lambda x:(len(families[x]),counts[x],x)) if counts[c]<100 or not singles[c]])
    # A label may be a sector or an activity. Ask for curator review of
    # unique, person-like leaf labels with occupational heads observed in train.
    heads=defaultdict(set)
    names=Counter(key(r["name"]) for r in scheme.values())
    for c,items in seeds.items():
        for text in items:
            if len(text.split())>=2:
                heads[text.split()[-1]].add(c)
    unseen=[]
    for c in sorted(scheme):
        name=key(scheme[c]["name"])
        if counts[c] or c in parents or not re.fullmatch(r"[a-z]+(?: [a-z]+){1,3}",name):
            continue
        head=name.split()[-1]
        if (names[name]!=1 or name in occupied or len(heads[head])<3
                or not head.endswith(("er","or","ist","man","smith","wright","ian","ant"))
                or set(name.split()) & {"other","others","unspecified","unknown","and","or","of","in"}):
            continue
        parent=tree[c]["parent"]
        unseen.append([c,name,scheme.get(parent,{}).get("name",""),head,len(heads[head]),"pending"])
    write("unseen_leaf_labels_REVIEW_ONLY.csv",
          ["uuid","scheme_label","parent","head","training_codes_with_head","status"],unseen)
    # Only learn occupational head transformations from same-code English pairs.
    # Exclude punctuation, compound heads and titles with embedded modifiers.
    def rewrite(t):
        words=t.split()
        if not re.fullmatch("[a-z]+( [a-z]+){1,2}",t):
            return
        if len(words)==3 and words[1]=="of":
            yield words[0],words[2]+" "+words[0]
        if len(words)==2:
            yield words[1],words[1]+" of "+words[0]
            yield "hyphen",words[0]+"-"+words[1]
    patterns=defaultdict(set)
    for c in sorted(seeds):
        for text in seeds[c]:
            if evidence[text]!={c}:
                continue
            for pattern,v in rewrite(text):
                if v in seeds[c] and evidence[v]=={c}:
                    patterns[pattern].add(c)
    write("pattern_support.csv",["pattern","supporting_codes"],
          [(p,len(s)) for p,s in sorted(patterns.items()) if len(s)>=3])
    proposals=defaultdict(list)
    for c in sorted(seeds):
        if counts[c]>=100:
            continue
        for text in sorted(seeds[c]):
            if evidence[text]!={c}:
                continue
            for pattern,v in rewrite(text):
                # Avoid semantic reversals such as 'handloom weaver' -> 'weaver of handloom'.
                if pattern!="hyphen" and not (pattern=="teacher" and text.startswith("teacher of ")):
                    continue
                if pattern=="hyphen" and not text.split()[-1].endswith(("er","or","ist","man","smith","wright","ian","ant")):
                    continue
                if v in occupied or len(patterns[pattern]-{c})<3:
                    continue
                proposals[v].append([c,scheme[c]["name"],counts[c],*examples[c,text],pattern,v,"pending"])
    selected=[]
    used=Counter()
    for v,rows in sorted(proposals.items()):
        c=rows[0][0]
        if len({r[0] for r in rows})==1 and used[c]<2:
            selected.append(rows[0])
            used[c]+=1
    write("english_candidates_REVIEW_ONLY.csv",
          ["uuid","scheme_name","train_rows","family_id","output_id","source","pattern","candidate","status"],selected)
    print("Unseen leaf label candidates",len(unseen))
    print("Codes, training labels, validation labels",len(scheme),sum(counts.values()),sum(support.values()))
    print("Candidates, codes",len(selected),len(used))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.repo,args.output)
