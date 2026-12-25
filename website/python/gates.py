# 把门的矩阵沿列拼起来，先算乘法，再拆开每个门。
def cell_params(rng, d, h, kind="GRU"):
    width = h*(3 if kind=="GRU" else 4)
    return [rng.normal(0, .24, shape) for shape in
            [(d,width), (h,width), (width,), (width,)]]

def recurrent(seq, params, kind="GRU", valid=None, start=None):
    W, U, a, b = params
    h = np.zeros((len(seq), U.shape[0])) if start is None else start
    c = np.zeros_like(h)
    outputs = []
    for j in range(seq.shape[1]):
        wx, uh = seq[:,j] @ W + a, h @ U + b
        keep = True if valid is None else valid[:,j,None]
        if kind=="GRU":
            xr, xz, xn = anp.split(wx, 3, axis=1)
            hr, hz, hn = anp.split(uh, 3, axis=1)
            r, z = sigmoid(xr+hr), sigmoid(xz+hz)
            update = z*h+(1-z)*anp.tanh(xn+r*hn)
        elif kind=="LSTM":
            i, f, g, o = anp.split(wx+uh, 4, axis=1)
            c = anp.where(keep, sigmoid(f)*c+sigmoid(i)*anp.tanh(g), c)
            update = sigmoid(o)*anp.tanh(c)
        else:
            raise ValueError(kind)
        h = anp.where(keep, update, h)
        outputs.append(h)
    return anp.stack(outputs, axis=1)
