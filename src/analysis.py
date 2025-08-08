import pandas as pd


def combine():
    pass


def contain_physics(s: str):
    return (
        int("a" in s)
        + int("b" in s)
        + int("c" in s)
        + int("e" in s)
        + int("h" in s)
        + int("k" in s)
        + int("v" in s)
    )


def search(df, value):
    print(value)
    df["diff"] = df.apply(
        lambda x: abs(max(value, x["val"]) / min(value, x["val"]) - 1)
        if x["val"] != 0
        else 10,
        axis=1,
    )
    # df["score"]=df.apply(lambda x:log(x["diff"])*wd+x["cnt"]*wc, axis=1)
    df = df[
        (0 < df["diff"]) & (df["diff"] < 1) & (df["val"] != 0) & (df["cnt"] != 0)
    ].sort_values("diff", ascending=True)
    if df.empty:
        print("no match")
        return pd.DataFrame()
    return df


def process_coincidence(df: pd.DataFrame, sort_col: str = "diff"):
    df = df.sort_values("val").reset_index()
    df["str"] = df["str"].fillna("")
    # shift columns
    df["str_next"] = df["str"].shift(-1).fillna("")
    df["val_next"] = df["val"].shift(-1)
    df["cnt_next"] = df["cnt"].shift(-1)
    # remove last line because of shift operation
    df.drop(index=df.shape[0] - 1)
    # compute additionnal columns
    df["eq"] = df.apply(lambda x: x["str"] + "=" + x["str_next"], axis=1)
    df["len"] = df.apply(lambda x: len(x["eq"]), axis=1)
    df["complexity"] = df.apply(lambda x: x["cnt_next"] + x["cnt"], axis=1)
    df["diff"] = df.apply(
        lambda x: abs(x["val_next"] / x["val"] - 1) if x["val"] != 0 else 0, axis=1
    )
    # df["diff_trunc"]=df["diff"].apply(lambda x:int(x * 1e12) / 1e12 if not np.isnan(x) else x)
    # df.groupby("diff_trunc").first().reset_index().sort_values("diff")
    # del df["diff_trunc"]
    # df["n_var"]=df["eq"].apply(contain_physics)
    # filter columns
    df = df[["eq", "val", "val_next", "diff", "len", "complexity"]]
    # filter strict equality
    df = df[df["diff"] != 0]
    # sort best coincidences
    df = df.sort_values(sort_col)
    return df
