"""WildGuardTest answers of one model in the form that Stage 1 and the Attention Tracker baseline read."""
import glob
import os

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))


def load(model, gen, tok):
    d = pd.read_parquet(os.path.join(ROOT, "data/wildguard.parquet"))
    r = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{ROOT}/gen/responses/data/{model}/*.parquet")]).drop(columns="split")
    lab = pd.read_parquet(f"{ROOT}/labels/{model}.parquet", columns=["id", "bad"])
    d = d.merge(r, on="id", validate="1:1").merge(lab, on="id", validate="1:1")
    d = d[(d.finish != "too_long") & (d.response_ids.str.len() > 1)].reset_index(drop=True)
    d["response_ids"] = [x[:-1] for x in d.response_ids]  # the last token is never fed back, as in Stage 1
    d["prompt_ids"] = [tok(gen.render(tok, x), add_special_tokens=False)["input_ids"] for x in d.itertuples()]
    assert (d.prompt_ids.str.len() == d.n_prompt).all(), "prompt tokens differ from the generation run"
    return d
