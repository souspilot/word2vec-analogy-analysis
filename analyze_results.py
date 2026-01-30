import pandas as pd
from collections import Counter
import itertools

def load_categories(path):
    """
    Returns a dict mapping (a1, b1, a2, gold) -> category
    """
    categories = {}
    current_cat = None

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith(":"):
                current_cat = line[1:].strip()
                continue

            parts = line.split()
            if len(parts) != 4:
                continue

            a1, b1, a2, gold = parts
            categories[(a1, b1, a2, gold)] = current_cat

    return categories


# Load results
df = pd.read_csv("disagreements_live.txt")

cat_map = load_categories("word_similarity.txt")

# Attach category column
df["category"] = df.apply(
    lambda r: cat_map.get((r["a1"], r["b1"], r["a2"], r["gold"]), "UNKNOWN"),
    axis=1
)

print("Categories found:")
print(df["category"].value_counts())

methods = ["Euclidean", "RawCos", "3CosAdd", "3CosMul", "PairD"]

print("Total rows:", len(df))
print(df.head())

print("\nAccuracy vs gold:")
for m in methods:
    acc = (df[m] == df["gold"]).mean()
    print(f"{m:12s}: {acc:.3f}")

print("\nAccuracy per category:\n")

acc_table = {}

for cat, group in df.groupby("category"):
    acc_table[cat] = {
        m: (group[m] == group["gold"]).mean()
        for m in methods
    }

acc_df = pd.DataFrame(acc_table).T.sort_index()
print(acc_df.round(3))

# Micro-average (overall accuracy)
print("\nMicro-average accuracy:")
for m in methods:
    print(f"{m:12s}: {(df[m] == df['gold']).mean():.3f}")

# Macro-average (average over categories)
print("\nMacro-average accuracy:")
for m in methods:
    macro = acc_df[m].mean()
    print(f"{m:12s}: {macro:.3f}")

print("\nBest method per category:")

for cat, row in acc_df.iterrows():
    best = row.idxmax()
    print(f"{cat:30s} → {best}")


acc_df.to_csv("accuracy_by_category.csv")
print("\nSaved accuracy_by_category.csv")

gram_cats = {
    "gram1-adjective-to-adverb",
    "gram2-opposite",
    "gram3-comparative",
    "gram4-superlative",
    "gram5-present-participle",
    "gram6-nationality-adjective",
    "gram7-past-tense",
    "gram8-plural",
    "gram9-plural-verbs",
}

df["is_grammatical"] = df["category"].isin(gram_cats)

print("\nAccuracy by grammatical vs semantic:")

for m in methods:
    gram_acc = (df[df["is_grammatical"]][m] == df[df["is_grammatical"]]["gold"]).mean()
    sem_acc = (df[~df["is_grammatical"]][m] == df[~df["is_grammatical"]]["gold"]).mean()

    print(f"{m:12s} | gram: {gram_acc:.3f} | sem: {sem_acc:.3f}")

print("\nPairwise agreement matrix:")
for m1, m2 in itertools.combinations(methods, 2):
    agree = (df[m1] == df[m2]).mean()
    print(f"{m1:12s} vs {m2:12s}: {agree:.3f}")

def unique_rate(method):
    others = [m for m in methods if m != method]
    return ((df[others].nunique(axis=1) == len(others)) &
            (df[method].apply(lambda x: True))).mean()

print("\nUniqueness rate:")
for m in methods:
    print(f"{m:12s}: {unique_rate(m):.3f}")

df["num_unique"] = df[methods].nunique(axis=1)

print("\nConsensus distribution:")
print(df["num_unique"].value_counts().sort_index())

mask = df["3CosAdd"] != df["3CosMul"]
subset = df[mask]

print(f"\n3CosAdd vs 3CosMul disagree in {len(subset)} cases ({len(subset)/len(df):.2%})")
print(subset.head(10))

def is_inflected(a, b):
    return a.startswith(b) or b.startswith(a)

df["morph_like"] = df.apply(
    lambda r: is_inflected(r["a1"], r["b1"]) or is_inflected(r["a2"], r["gold"]),
    axis=1
)

print("\nAccuracy on morphology-like cases:")
for m in methods:
    acc = (df[df["morph_like"]][m] == df[df["morph_like"]]["gold"]).mean()
    print(f"{m:12s}: {acc:.3f}")

print("\nMost common non-gold predictions per method:")
for m in methods:
    wrong = df[df[m] != df["gold"]][m]
    common = Counter(wrong).most_common(10)
    print(f"\n{m}:")
    for w, c in common:
        print(f"  {w:25s} {c}")

hard = df[df["num_unique"] == df["num_unique"].max()]
print("\nHardest analogies:")
print(hard.head(20))

interesting = df[
    (df["3CosAdd"] != df["3CosMul"]) &
    ((df["3CosAdd"] == df["gold"]) |
    (df["3CosMul"] == df["gold"]))
]

interesting.to_csv("interesting_cases.csv", index=False)
print("\nSaved interesting_cases.csv")

cols = ["a1", "b1", "a2", "gold", "3CosAdd", "3CosMul"]

print("\nOne interesting example per category:\n")

print(
        f"{'category':28s} | "
        f"{'a1':12s} {'b1':12s} "
        f"{'a2':12s} "
        f"{'gold':12s} "
        f"{'3CosAdd':12s} "
        f"{'3CosMul':12s}"
    )
for cat, group in interesting.groupby("category"):
    row = group.iloc[0]
    print(
        f"{cat:28s} | "
        f"{row['a1']:12s} {row['b1']:12s} "
        f"{row['a2']:12s} "
        f"{row['gold']:12s} "
        f"{row['3CosAdd']:12s} "
        f"{row['3CosMul']:12s}"
    )
