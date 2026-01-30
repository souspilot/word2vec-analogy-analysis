import numpy as np
from gensim.models import KeyedVectors
from tqdm import tqdm
import time

OUT_PATH = "disagreements_live.txt"
LOG_EVERY = 10  # flush every N disagreements

# ----------------------------
# Load word2vec (with timing)
# ----------------------------
W2V_PATH = "w2v.bin"

t0 = time.time()
print("Loading word2vec...")
model = KeyedVectors.load_word2vec_format(W2V_PATH, binary=True)
print(f"Loaded vectors in {time.time() - t0:.1f}s")

t0 = time.time()
W = model.vectors                # shape: (V, D), NOT normalized
W_sqnorm = np.einsum("ij,ij->i", W, W)

W_norm = model.get_normed_vectors()  # shape: (V, D), L2-normalized

words = model.index_to_key
word2idx = model.key_to_index
V, D = W.shape
print(f"Preprocessed embeddings in {time.time() - t0:.1f}s")

del model
import gc
gc.collect()

# ----------------------------
# Utility functions
# ----------------------------

def mask_excluded(scores, cand_idx, exclude_idx, bad_value):
    # cand_idx: array of global indices
    # scores: array aligned with cand_idx
    mask = np.isin(cand_idx, list(exclude_idx))
    scores[mask] = bad_value


def get_candidate_indices(a1, b1, a2, topk):
    # cosine scores
    vb1 = W_norm[word2idx[b1]]
    va2 = W_norm[word2idx[a2]]

    s1 = W_norm @ vb1
    s2 = W_norm @ va2

    # top-k from both
    idx1 = np.argpartition(-s1, topk)[:topk]
    idx2 = np.argpartition(-s2, topk)[:topk]

    # union
    return np.unique(np.concatenate([idx1, idx2]))


def compute_base_scores(a1, b1, a2, cand_idx):
    vb1 = W_norm[word2idx[b1]]
    va1 = W_norm[word2idx[a1]]
    va2 = W_norm[word2idx[a2]]

    s_b1 = W_norm[cand_idx] @ vb1
    s_a1 = W_norm[cand_idx] @ va1
    s_a2 = W_norm[cand_idx] @ va2

    return s_b1, s_a1, s_a2


# ----------------------------
# Scoring formulations
# ----------------------------

def method1(a1, b1, a2, cand_idx, exclude_idx):
    t = W[word2idx[b1]] - W[word2idx[a1]] + W[word2idx[a2]]
    scores = W_sqnorm[cand_idx] - 2 * (W[cand_idx] @ t)

    mask_excluded(scores, cand_idx, exclude_idx, np.inf)
    return words[cand_idx[np.argmin(scores)]]


def method2(a1, b1, a2, cand_idx, exclude_idx):
    # 1. Construct the target vector T using NON-normalized vectors (W)
    t = W[word2idx[b1]] - W[word2idx[a1]] + W[word2idx[a2]]
    
    # 2. Compute Dot Product with normalized candidates (W_norm)
    # Cosine(w, t) = (w . t) / (|w| * |t|)
    # Since candidates are from W_norm, |w|=1.
    # Since |t| is constant for this analogy, we just maximize (w . t).
    scores = W_norm[cand_idx] @ t

    mask_excluded(scores, cand_idx, exclude_idx, -np.inf)
    return words[cand_idx[np.argmax(scores)]]


def method3(s_b1, s_a1, s_a2, cand_idx, exclude_idx):
    scores = s_b1 - s_a1 + s_a2
    mask_excluded(scores, cand_idx, exclude_idx, -np.inf)
    return words[cand_idx[np.argmax(scores)]]


def method4(s_b1, s_a1, s_a2, cand_idx, exclude_idx, eps=1e-6):
    # Transform cosines to [0, 1] range
    # s_x is the array of cosine similarities for all candidates
    cp_b1 = (s_b1 + 1.0) / 2.0
    cp_a1 = (s_a1 + 1.0) / 2.0
    cp_a2 = (s_a2 + 1.0) / 2.0

    # 3CosMul formula
    scores = (cp_b1 * cp_a2) / (cp_a1 + eps)
    
    mask_excluded(scores, cand_idx, exclude_idx, -np.inf)
    return words[cand_idx[np.argmax(scores)]]


def method5(a1, b1, a2, cand_idx, exclude_idx, s_a2, eps=1e-6):
    """
    Method 5 (Optimized): PairDirection
    Maximizes Cosine(w - a2, b1 - a1)
    """
    v_b1 = W_norm[word2idx[b1]]
    v_a1 = W_norm[word2idx[a1]]
    v_a2 = W_norm[word2idx[a2]]

    # 1. Numerator: (w - a2) . (b1 - a1)
    # Expand: w . (b1 - a1) - a2 . (b1 - a1)
    relation_vec = v_b1 - v_a1
    
    # This term is constant for all candidates
    correction_term = v_a2 @ relation_vec 
    
    # This is the only matrix-vector multiplication needed (K x D)
    # If s_b1 and s_a1 were passed in, we could even optimize this to (s_b1 - s_a1)
    # But usually, explicit dot product here is safer for precision.
    term_1 = W_norm[cand_idx] @ relation_vec
    
    numerator = term_1 - correction_term

    # 2. Denominator: ||w - a2||
    # Optimization: Use s_a2 (cosine similarity) to find distance
    # sqrt(2 - 2*cos) is much faster than linalg.norm on difference vectors
    dist_sq = 2.0 - 2.0 * s_a2
    
    # Clamp to avoid sqrt(negative) due to float precision
    dist_sq = np.maximum(dist_sq, 0.0) 
    denominator = np.sqrt(dist_sq)

    # 3. Final Score
    scores = numerator / (denominator + eps)

    mask_excluded(scores, cand_idx, exclude_idx, -np.inf)
    return words[cand_idx[np.argmax(scores)]]


# ----------------------------
# Main evaluation loop (with tqdm)
# ----------------------------
disagreements = []
out_f = open(OUT_PATH, "w", buffering=1)
out_f.write("a1,b1,a2,gold,Euclidean,RawCos,3CosAdd,3CosMul,PairD\n")

with open("word_similarity.txt") as f:
    lines = f.readlines()

print(f"Processing {len(lines)} analogies...")

for line in tqdm(lines, desc="Analogies"):
    parts = line.strip().split()
    if len(parts) != 4:
        continue
    a1, b1, a2, gold = parts

    if any(w not in word2idx for w in [a1, b1, a2]):
        continue

    exclude = {a1, b1, a2}
    exclude_idx = {word2idx[w] for w in exclude}

    cand_idx = get_candidate_indices(a1, b1, a2, topk=1000)

    r1 = method1(a1, b1, a2, cand_idx, exclude_idx)
    r2 = method2(a1, b1, a2, cand_idx, exclude_idx)
    s_b1, s_a1, s_a2 = compute_base_scores(a1, b1, a2, cand_idx)
    r3 = method3(s_b1, s_a1, s_a2, cand_idx, exclude_idx)
    r4 = method4(s_b1, s_a1, s_a2, cand_idx, exclude_idx)
    r5 = method5(a1, b1, a2, cand_idx, exclude_idx, s_a2)

    disagreements.append((a1, b1, a2, gold, r1, r2, r3, r4, r5))
    out_f.write(
        f"{a1},{b1},{a2},{gold},{r1},{r2},{r3},{r4},{r5}\n"
    )
    if len(disagreements) % LOG_EVERY == 0:
        out_f.flush()

out_f.close()

print(f"\nFound {len(disagreements)} disagreements\n")
for d in disagreements[:20]:
    print(d)
