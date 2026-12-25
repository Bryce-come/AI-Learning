# 小语料的 Skip-gram 负采样，按整个词对批次更新。没有后台训练线程。
from collections import Counter

def train_vectors(sentences, seed=42, sample=0, epochs=100, dim=50, window=3, subwords=False):
    rng = np.random.default_rng(seed)
    counts = Counter(w for row in sentences for w in row)
    words = list(counts)
    vocab = {w:i for i,w in enumerate(words)}
    freq = np.array(list(counts.values()), float)
    freq /= freq.sum()
    keep = np.minimum(1, np.sqrt(sample/freq) + sample/freq) if sample else np.ones(len(freq))
    noise = freq**.75
    inputs = rng.normal(0,.06,(len(words),dim))
    output = np.zeros_like(inputs)
    buckets = rng.normal(0,.06,(5000,dim)) if subwords else None
    def pieces(word):
        from zlib import crc32
        s = "<"+word+">"
        return [crc32(s[i:i+n].encode())%len(buckets) for n in range(3,7)
                for i in range(len(s)-n+1)]
    mix = np.zeros((len(words), 0 if not subwords else len(buckets)))
    if subwords:
        for w,k in vocab.items():
            ids = pieces(w)
            if ids:
                np.add.at(mix[k], ids, 1/len(ids))
        used = np.flatnonzero(mix.sum(0))
    for _ in range(epochs):
        pairs = []
        for sentence in sentences:
            row = [vocab[w] for w in sentence if rng.random() < keep[vocab[w]]]
            pairs.extend((x,y) for i,x in enumerate(row) for j,y in enumerate(row) if 0<abs(i-j)<=window)
        if not pairs:
            continue
        src, dst = np.array(pairs).T
        label = np.zeros((len(src),6))
        label[:,0] = 1
        target = rng.choice(len(words),label.shape,p=noise/noise.sum())
        target[:,0] = dst
        vecs = inputs + mix[:,used]@buckets[used] if subwords else inputs
        x, y = vecs[src], output[target]
        score = (x[:,None,:]*y).sum(2)
        g = (label-1/(1+np.exp(-score))) * .023
        g[:,1:] *= target[:,1:]!=dst[:,None]
        delta = np.zeros_like(inputs)
        np.add.at(delta, src, (g[:,:,None]*y).sum(1))
        np.add.at(output, target, g[:,:,None]*x[:,None,:])
        inputs += delta
        if subwords:
            buckets[used] += mix[:,used].T @ delta

    class Vectors:
        def __getitem__(self, word):
            if word in vocab:
                return self.vectors[vocab[word]]
            if subwords and pieces(word):
                return buckets[pieces(word)].mean(0)
            raise KeyError(word)

        def similarity(self, a, b):
            return unit(self[a])@unit(self[b])

    result = Vectors()
    result.key_to_index, result.index_to_key = vocab, words
    result.vectors = inputs+mix[:,used]@buckets[used] if subwords else inputs
    result.vector_size, result.buckets = dim, buckets
    return result

def vectors(seed=42, sample=0):
    return train_vectors(corpus(), seed, sample)
