def mlp(rng, h):
    return [rng.uniform(-1/np.sqrt(d),1/np.sqrt(d),shape).astype("float32")
            for d,shape in [(784,(784,h)),(784,h),(h,(h,10)),(h,10)]]

def predict(p,x):
    W,b,V,c = p
    return anp.maximum(x@W+b,0)@V+c

def digit_model():
    rng = np.random.default_rng(22)
    with np.load(DATA/"mnist_small.npz",allow_pickle=False) as d:
        x,y,xt,yt = [d[k] for k in ("train_x","train_y","test_x","test_y")]
    x,xt = [a.astype("float32").reshape(len(a),784)/255 for a in [x,xt]]
    net = mlp(rng,64)
    batches = iter([ids[j:j+64] for ids in [rng.permutation(len(x)) for _ in range(4)]
                    for j in range(0,len(x),64)])
    def objective(p):
        ids = next(batches)
        return ce(predict(p,x[ids]),y[ids])
    adam(net,objective,4*math.ceil(len(x)/64),.006)
    return net,x,y,xt,yt

def mask(w, fraction=.3):
    keep = np.ones_like(w)
    keep.flat[np.argsort(abs(w).ravel())[:round(w.size*fraction)]] = 0
    return keep

def size(p):
    return sum(t.nbytes for t in p)

def measure(fn,n=20):
    for _ in range(3):
        fn()
    values = []
    for _ in range(n):
        start = perf_counter_ns()
        fn()
        values.append((perf_counter_ns()-start)/1e6)
    return np.percentile(values,[50,95])
