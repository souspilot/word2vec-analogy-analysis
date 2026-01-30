import numpy as np
from gensim.models import KeyedVectors
from tqdm import tqdm
import time

# ----------------------------
# Load word2vec (with timing)
# ----------------------------
W2V_PATH = "w2v.bin"

t0 = time.time()
print("Loading word2vec...")
model = KeyedVectors.load_word2vec_format(W2V_PATH, binary=True)
print(f"Loaded vectors in {time.time() - t0:.1f}s")

W = model.vectors                # shape: (V, D), NOT normalized
W_norm = model.get_normed_vectors()  # shape: (V, D), L2-normalized

words = model.index_to_key
word2idx = model.key_to_index
V, D = W.shape

# ----------------------------
# Utility functions
# ----------------------------
def cosine(u, v):
    return np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))

def get_candidates(exclude):
    return [w for w in model.index_to_key if w not in exclude]

# ----------------------------
# Scoring formulations
# ----------------------------

def method1_verbose(a1, b1, a2, candidates, eps=1e-6):
    target = model[b1] - model[a1] + model[a2]
    best_w, best_score = None, 1e9
    for w in tqdm(candidates, desc="Candidates", leave=False):
        score = min(candidates, key=lambda w: np.linalg.norm(model[w] - target))
        if score < best_score:
            best_score = score
            best_w = w
    return best_w

def method1(a1, b1, a2, candidates):
    target = model[b1] - model[a1] + model[a2]
    return min(candidates, key=lambda w: np.linalg.norm(model[w] - target))

def method1_fast(a1, b1, a2, exclude):
    target = W[word2idx[b1]] - W[word2idx[a1]] + W[word2idx[a2]]

    # Compute squared L2 distance for all words
    diff = W - target
    scores = np.einsum("ij,ij->i", diff, diff)  # ||w - target||^2

    for w in exclude:
        scores[word2idx[w]] = np.inf

    return words[np.argmin(scores)]

def method2(a1, b1, a2, candidates):
    target = model[b1] - model[a1] + model[a2]
    return max(candidates, key=lambda w: cosine(model[w], target))

def method2_fast(a1, b1, a2, exclude):
    target = (
        W_norm[word2idx[b1]]
        - W_norm[word2idx[a1]]
        + W_norm[word2idx[a2]]
    )

    scores = W_norm @ target

    for w in exclude:
        scores[word2idx[w]] = -np.inf

    return words[np.argmax(scores)]


def method3(a1, b1, a2, candidates):
    return max(
        candidates,
        key=lambda w: (
            cosine(model[w], model[b1])
            - cosine(model[w], model[a1])
            + cosine(model[w], model[a2])
        )
    )

def method3_fast(a1, b1, a2, exclude):
    vb1 = W_norm[word2idx[b1]]
    va1 = W_norm[word2idx[a1]]
    va2 = W_norm[word2idx[a2]]

    scores = (W_norm @ vb1) - (W_norm @ va1) + (W_norm @ va2)

    for w in exclude:
        scores[word2idx[w]] = -np.inf

    return words[np.argmax(scores)]

def method4(a1, b1, a2, candidates, eps=1e-6):
    return max(
        candidates,
        key=lambda w: (
            cosine(model[w], model[b1]) *
            cosine(model[w], model[a2])
        ) / (cosine(model[w], model[a1]) + eps)
    )

def method4_fast(a1, b1, a2, exclude, eps=1e-6):
    vb1 = W_norm[word2idx[b1]]
    va1 = W_norm[word2idx[a1]]
    va2 = W_norm[word2idx[a2]]

    num = (W_norm @ vb1) * (W_norm @ va2)
    denom = (W_norm @ va1) + eps

    scores = num / denom

    for w in exclude:
        scores[word2idx[w]] = -np.inf

    return words[np.argmax(scores)]


# ----------------------------
# Main evaluation loop (with tqdm)
# ----------------------------
disagreements = []

with open("word_similarity.txt") as f:
    lines = f.readlines()

print(f"Processing {len(lines)} analogies...")

for line in tqdm(lines, desc="Analogies"):
    parts = line.strip().split()
    if len(parts) != 4:
        continue

    a1, b1, a2, gold = parts

    if any(w not in model for w in [a1, b1, a2]):
        continue

    exclude = {a1, b1, a2}

    try:
        r1 = method1_fast(a1, b1, a2, exclude)
        r2 = method2_fast(a1, b1, a2, exclude)
        r3 = method3_fast(a1, b1, a2, exclude)
        r4 = method4_fast(a1, b1, a2, exclude)
    except Exception:
        continue

    if len({r1, r2, r3, r4}) > 1:
        disagreements.append({
            "a1": a1,
            "b1": b1,
            "a2": a2,
            "gold": gold,
            "m1": r1,
            "m2": r2,
            "m3": r3,
            "m4": r4,
        })

# ----------------------------
# Print summary
# ----------------------------
print(f"\nFound {len(disagreements)} disagreements\n")
for d in disagreements[:20]:
    print(d)
