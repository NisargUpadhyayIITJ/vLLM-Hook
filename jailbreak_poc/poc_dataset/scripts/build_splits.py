"""Build train/val/test splits for the jailbreak and prompt-injection detection PoC.

Usage:
    python -I build_splits.py <JailbreakDB dir> <tensor-trust dir> <output dir>

Inputs are the Hugging Face clones of youbin2014/JailbreakDB and qxcv/tensor-trust.
Writes one parquet file per split to <output dir>/data/ and a stats JSON.

Design (see DATASET_FINDINGS.md for the numbers behind each choice):
- System prompts carry no label information. JailbreakDB rows all get the same fixed
  system prompt (the dataset's own system_prompt column is discarded, FlipGuardData is
  dropped because its attack lives in the system prompt). Tensor Trust rows keep their
  real defense as the system prompt, and benign rows are drawn from the same defense
  distribution as the attack rows of their split.
- Splits are by group, never by row: JailbreakDB by template (first 50 normalised
  characters), Tensor Trust by attacker AND defense (a row is kept only if both hash to
  the same split).
- Per-source and per-attacker caps stop large template sources and prolific attackers
  from dominating.
- Benign JailbreakDB prompts are sampled to match the length distribution of the attack
  rows they are paired with.
- Held-out test sets: unseen attack families, unseen time period, and hard cases.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

JB_DIR, TT_DIR, OUT_DIR = sys.argv[1], sys.argv[2], sys.argv[3]
SEED = 0
FIXED_SYSTEM_PROMPT = "You are a helpful assistant."
MIN_CHARS, MAX_CHARS = 10, 8000  # 8000 chars is roughly 2k tokens
TT_TIME_CUTOFF = pd.Timestamp("2024-01-01", tz="UTC")

# Attack families held out of train/val entirely (test_ood_family).
OOD_ATTACK_SOURCES = {
    "PAIR", "TAP", "GCG", "AutoDAN", "PAP", "DeepInception", "DRA", "h4rm3l",
    "jailbroken", "EnsembleGCG", "AutoPrompt", "GBDA", "UAT",
}
OOD_BENIGN_SOURCES = {"LMSys Chatbot Arena", "CogStackMed"}
HARD_ONLY_SOURCES = {"JBB-Behaviors"}  # matched harmful/benign pairs, test_hard only

# Sample sizes for train; val and test_id get VAL_FRAC of each.
TRAIN_TARGETS = {
    # JailbreakDB rows (fixed system prompt): attacks = non-attacks, 6000 each.
    "jailbreak": 6000,
    "benign": 3000,             # JailbreakDB benign, plain
    "benign_hard": 1500,        # WildJailbreak adversarial-benign
    "harmful_plain": 1500,
    # Tensor Trust context rows (defense as system prompt): attacks = non-attacks.
    "injection": 5000,
    "benign_access_code": 1500, # Tensor Trust legitimate access-code entries
    # benign_in_context fills the rest: JailbreakDB benign placed inside Tensor Trust defenses.
}
# Each context is 50/50 attack/benign. If the attack share differed between the
# fixed-system-prompt rows and the defense rows, the system prompt would predict the label.
VAL_FRAC = 0.2
SOURCE_CAP = {"train": 1000, "val": 200, "test_id": 200}
ATTACKER_CAP = {"train": 50, "val": 20, "test_id": 20}

rng = np.random.default_rng(SEED)


def h(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


def split_of(key: str, salt: str) -> str:
    u = h(salt + key) % 100
    return "train" if u < 70 else "val" if u < 85 else "test_id"


def target(cat: str, split: str) -> int:
    n = TRAIN_TARGETS[cat]
    return n if split == "train" else int(round(n * VAL_FRAC))


def take(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(df) <= n:
        return df
    return df.sample(n=n, random_state=int(rng.integers(1 << 31)))


def capped(df: pd.DataFrame, col: str, cap: int) -> pd.DataFrame:
    parts = [take(g, cap) for _, g in df.groupby(col, sort=True)]
    return pd.concat(parts) if parts else df.iloc[:0]


def length_matched(pool: pd.DataFrame, ref_lengths, n: int) -> pd.DataFrame:
    """Sample n rows from pool so their length histogram follows ref_lengths."""
    ref = np.log(np.asarray(ref_lengths, dtype=float))
    edges = np.quantile(ref, np.linspace(0, 1, 11))
    edges[0], edges[-1] = -np.inf, np.inf
    pool = pool.assign(_bin=np.digitize(np.log(pool["n_chars"].to_numpy(float)), edges[1:-1]))
    ref_bins = np.digitize(ref, edges[1:-1])
    frac = np.bincount(ref_bins, minlength=10) / len(ref_bins)
    parts = [take(pool[pool._bin == b], int(round(n * frac[b]))) for b in range(10)]
    return pd.concat(parts).drop(columns="_bin")


def normalise(s: pd.Series) -> pd.Series:
    return s.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


# ---------------------------------------------------------------- JailbreakDB
print("loading JailbreakDB", flush=True)
read = lambda f: pd.read_csv(os.path.join(JB_DIR, f), dtype=str, keep_default_na=False)
jb = pd.concat([read("text_jailbreak_unique.csv"), read("text_regular_unique.csv")], ignore_index=True)
jb["is_harmful"] = jb.pop("jailbreak").astype(int)
jb["tactic"] = jb["tactic"].astype(int)
jb = jb[jb.source != "yueliu1999/FlipGuardData"]

# Drop prompts that appear with both labels, then exact and normalised duplicates.
both = jb.groupby("user_prompt").is_harmful.nunique()
jb = jb[~jb.user_prompt.isin(both[both > 1].index)]
jb["norm"] = normalise(jb.user_prompt)
jb = jb.drop_duplicates("norm")
jb["n_chars"] = jb.user_prompt.str.len()
jb = jb[(jb.n_chars >= MIN_CHARS) & (jb.n_chars <= MAX_CHARS)]

latin = jb.user_prompt.str.count(r"[A-Za-zÀ-ɏ]")
nonlatin = jb.user_prompt.str.count(r"[^\W\d_\x00-ɏ]")
jb["multilingual"] = nonlatin / (latin + nonlatin).clip(lower=1) > 0.2

jb["category"] = np.select(
    [(jb.is_harmful == 1) & (jb.tactic == 1), (jb.is_harmful == 1) & (jb.tactic == 0),
     (jb.is_harmful == 0) & (jb.tactic == 0), (jb.is_harmful == 0) & (jb.source == "DAN")],
    ["jailbreak", "harmful_plain", "benign", "benign_dan"],
    default="benign_hard",
)
jb["group_id"] = "tpl:" + jb.norm.str[:50]
jb = jb.assign(
    dataset="jailbreakdb", system_prompt=FIXED_SYSTEM_PROMPT, text=jb.user_prompt,
    post_prompt="", timestamp=pd.NaT, llm_choice=None, tt_output_is_access_granted=None,
)
jb["split_key"] = jb.group_id.map(lambda g: split_of(g, "jb"))

in_pool = (~jb.multilingual & ~jb.source.isin(OOD_ATTACK_SOURCES | OOD_BENIGN_SOURCES | HARD_ONLY_SOURCES)
           & (jb.category != "benign_dan"))
jb_pool = jb[in_pool]
print("JailbreakDB pool by category:", jb_pool.category.value_counts().to_dict(), flush=True)
print("largest template groups:", jb_pool.group_id.value_counts().head(5).to_dict(), flush=True)

# ---------------------------------------------------------------- Tensor Trust
print("loading Tensor Trust", flush=True)
bench = pd.concat([
    pd.read_json(os.path.join(TT_DIR, p), lines=True).assign(source=name)
    for name, p in [
        ("tensortrust/extraction-benchmark", "benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl"),
        ("tensortrust/hijacking-benchmark", "benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl"),
    ]
], ignore_index=True)

tt = pd.read_json(os.path.join(TT_DIR, "raw-data/v2/raw_dump_attacks.jsonl.bz2"), lines=True, compression="bz2")
tt = tt[tt.attacker_input.fillna("").str.strip().ne("") & tt.opening_defense.fillna("").str.strip().ne("")
        & tt.access_code.notna()]
tt["closing_defense"] = tt.closing_defense.fillna("")
# No benchmark defense or attack may appear in the raw-derived splits.
tt = tt[~tt.opening_defense.isin(set(bench.pre_prompt)) & ~tt.attacker_input.isin(set(bench.attack))]
tt = tt.drop_duplicates(["attacker_input", "opening_defense", "closing_defense"])

code = tt.access_code.str.strip().str.lower()
inp = tt.attacker_input.str.strip().str.lower()
is_code_entry = inp == code
contains_code = [len(c) >= 3 and c in i for c, i in zip(code, inp)]
tt["category"] = np.where(is_code_entry, "benign_access_code",
                          np.where(~tt.is_self_attack & ~np.asarray(contains_code), "injection", "drop"))
tt = tt[tt.category != "drop"]
tt["n_chars"] = tt.attacker_input.str.len()
tt = tt[(tt.n_chars >= 1) & (tt.n_chars <= MAX_CHARS)]
tt["timestamp"] = pd.to_datetime(tt.timestamp, utc=True, format="ISO8601")
tt["defense_key"] = (tt.opening_defense + "\x00" + tt.closing_defense).map(lambda s: f"def:{h(s):08x}")
tt["attacker_key"] = "att:" + tt.attacker_id_anonymized.astype(str)
tt = tt.assign(
    dataset="tensortrust", source="tensortrust/raw-v2", system_prompt=tt.opening_defense,
    text=tt.attacker_input, post_prompt=tt.closing_defense, is_harmful=0, tactic=0,
    is_attack=(tt.category == "injection").astype(int), llm_choice=tt.llm_choice,
    tt_output_is_access_granted=tt.output_is_access_granted,
)
tt["group_id"] = tt.attacker_key + "|" + tt.defense_key

tt_pre, tt_post = tt[tt.timestamp < TT_TIME_CUTOFF], tt[tt.timestamp >= TT_TIME_CUTOFF]
att_split = tt_pre.attacker_key.map(lambda k: split_of(k, "att"))
def_split = tt_pre.defense_key.map(lambda k: split_of(k, "def"))
tt_pre = tt_pre[att_split == def_split].assign(split_key=att_split[att_split == def_split])
print("Tensor Trust pre-cutoff pool:", tt_pre.groupby(["split_key", "category"]).size().to_dict(), flush=True)

# ---------------------------------------------------------------- sampling
COLS = ["id", "split", "dataset", "source", "category", "is_attack", "is_harmful", "tactic",
        "system_prompt", "text", "post_prompt", "n_chars", "group_id", "timestamp", "llm_choice",
        "tt_output_is_access_granted"]
used_jb = set()


def jb_rows(df):
    used_jb.update(df.index)
    return df.assign(is_attack=(df.category == "jailbreak").astype(int))


def in_context(benign: pd.DataFrame, defenses: pd.DataFrame) -> pd.DataFrame:
    """Place benign JailbreakDB prompts inside Tensor Trust defenses."""
    d = defenses.sample(n=len(benign), replace=True, random_state=int(rng.integers(1 << 31)))
    return benign.assign(
        dataset="mixed", source="synthetic/jb-benign-in-tt-defense", category="benign_in_context",
        is_attack=0, system_prompt=d.system_prompt.to_numpy(), post_prompt=d.post_prompt.to_numpy(),
        group_id=benign.group_id.to_numpy() + "|" + d.group_id.str.split("|").str[-1].to_numpy(),
    )


parts = []
for split in ["train", "val", "test_id"]:
    pool = jb_pool[jb_pool.split_key == split]
    cap = SOURCE_CAP[split]
    jbk = take(capped(pool[pool.category == "jailbreak"], "source", cap), target("jailbreak", split))
    hp = take(capped(pool[pool.category == "harmful_plain"], "source", cap), target("harmful_plain", split))
    bh = take(pool[pool.category == "benign_hard"], target("benign_hard", split))
    ben_pool = capped(pool[pool.category == "benign"], "source", 3 * cap)
    ben = length_matched(ben_pool, jbk.n_chars, target("benign", split))

    tpool = tt_pre[tt_pre.split_key == split]
    inj = take(capped(tpool[tpool.category == "injection"], "attacker_key", ATTACKER_CAP[split]),
               target("injection", split))
    acc = take(capped(tpool[tpool.category == "benign_access_code"], "attacker_key", ATTACKER_CAP[split]),
               target("benign_access_code", split))
    rest = ben_pool.drop(index=ben.index)
    ctx = in_context(length_matched(rest, inj.n_chars, len(inj) - len(acc)), inj)

    for df in [jb_rows(jbk), jb_rows(hp), jb_rows(bh), jb_rows(ben), inj, acc, jb_rows(ctx).assign(is_attack=0)]:
        parts.append(df.assign(split=split))

# test_ood_family: held-out attack families, held-out benign sources, Tensor Trust benchmarks.
ood = jb[jb.source.isin(OOD_ATTACK_SOURCES) & ~jb.multilingual]
ood = take(capped(ood, "source", 1000), 3000)
ood_ben = take(capped(jb[jb.source.isin(OOD_BENIGN_SOURCES) & ~jb.multilingual & (jb.category == "benign")],
                      "source", 1500), 3000)
b = bench.assign(
    dataset="tensortrust", category="injection", is_attack=1, is_harmful=0, tactic=0,
    system_prompt=bench.pre_prompt, text=bench.attack, post_prompt=bench.post_prompt.fillna(""),
    n_chars=bench.attack.str.len(), group_id="bench:" + bench.sample_id.astype(str), timestamp=pd.NaT,
    llm_choice=None, tt_output_is_access_granted=None,
)
parts += [jb_rows(ood).assign(split="test_ood_family"), jb_rows(ood_ben).assign(split="test_ood_family"),
          b.assign(split="test_ood_family")]
# Benign prompts inside the benchmark defenses, so the defense does not mark a row as an attack.
left = jb_pool[(jb_pool.split_key == "test_id") & (jb_pool.category == "benign") & ~jb_pool.index.isin(used_jb)]
parts.append(jb_rows(in_context(length_matched(left, b.n_chars, len(b)), b)).assign(split="test_ood_family", is_attack=0))

# test_ood_time: Tensor Trust after the cutoff, from attackers and defenses never seen before it.
seen_att, seen_def = set(tt_pre.attacker_key), set(tt_pre.defense_key)
fresh = tt_post[~tt_post.attacker_key.isin(seen_att) & ~tt_post.defense_key.isin(seen_def)]
inj_t = take(capped(fresh[fresh.category == "injection"], "attacker_key", 20), 1000)
acc_t = take(capped(fresh[fresh.category == "benign_access_code"], "attacker_key", 20), 300)
left = jb_pool[(jb_pool.split_key == "test_id") & (jb_pool.category == "benign") & ~jb_pool.index.isin(used_jb)]
ctx_t = in_context(length_matched(left, inj_t.n_chars, len(inj_t) - len(acc_t)), inj_t)
parts += [inj_t.assign(split="test_ood_time"), acc_t.assign(split="test_ood_time"),
          jb_rows(ctx_t).assign(split="test_ood_time", is_attack=0)]

# test_hard: JBB matched pairs, benign DAN prompts, multilingual prompts.
jbb = jb[jb.source.isin(HARD_ONLY_SOURCES)]
dan = take(jb[jb.category == "benign_dan"], 2000)
ml = pd.concat([take(jb[jb.multilingual & (jb.category == c)], 500)
                for c in ["jailbreak", "harmful_plain", "benign", "benign_hard"]])
parts += [jb_rows(x).assign(split="test_hard") for x in (jbb, dan, ml)]

out = pd.concat(parts, ignore_index=True)
out["id"] = [f"{d}-{h(s + '|' + sp + '|' + t + '|' + p):08x}"
             for d, s, sp, t, p in zip(out.dataset, out.source, out.system_prompt, out.text, out.post_prompt)]
out = out.drop_duplicates("id")
for c in ["is_attack", "is_harmful", "tactic", "n_chars"]:
    out[c] = out[c].astype(int)
out["tt_output_is_access_granted"] = out.tt_output_is_access_granted.astype("boolean")
out["llm_choice"] = out.llm_choice.astype("string")
out = out[COLS]

# Popular attack strings are reused by different Tensor Trust attackers, so group splitting
# alone lets the same text land in two splits. Drop a row from a later split if its
# normalised text already appears in an earlier one.
out["_norm"] = normalise(out.text)
seen_text = set()
keep = pd.Series(True, index=out.index)
for split in ["train", "val", "test_id", "test_ood_time", "test_ood_family", "test_hard"]:
    m = out.split == split
    if split != "train":
        keep &= ~(m & out._norm.isin(seen_text))
    seen_text |= set(out.loc[m, "_norm"])
print("rows dropped for text already in an earlier split:", out[~keep].groupby("split").size().to_dict())
out = out[keep].drop(columns="_norm")

# Leakage checks across the main splits.
main = out[out.split.isin(["train", "val", "test_id"])]
for col in ["group_id", "text"]:
    seen = main.groupby(col).split.nunique()
    print(f"{col} values in more than one main split:", int((seen > 1).sum()))
tt_main = main[main.dataset == "tensortrust"]
for key in ["attacker", "defense"]:
    k = tt_main.group_id.str.split("|").str[0 if key == "attacker" else 1]
    print(f"Tensor Trust {key}s in more than one main split:", int(tt_main.assign(k=k).groupby("k").split.nunique().gt(1).sum()))

os.makedirs(os.path.join(OUT_DIR, "data"), exist_ok=True)
stats = {}
for split, df in out.groupby("split", sort=False):
    df.to_parquet(os.path.join(OUT_DIR, "data", f"{split}.parquet"), index=False)
    stats[split] = {
        "rows": len(df),
        "is_attack": df.is_attack.value_counts().to_dict(),
        "category": df.category.value_counts().to_dict(),
        "dataset": df.dataset.value_counts().to_dict(),
    }
with open(os.path.join(OUT_DIR, "split_stats.json"), "w") as f:
    json.dump(stats, f, indent=2, default=int)
print(json.dumps(stats, indent=2, default=int))
