with np.load(DATA/"cnn.npz",allow_pickle=False) as weights:
    w1,b1,w2,b2,w3,b3 = [weights[k] for k in weights.files]

def conv(x,w,b):
    n,c,h,d = x.shape
    padded = np.pad(x,((0,0),(0,0),(1,1),(1,1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded,(3,3),axis=(2,3))
    patches = windows.transpose(0,2,3,1,4,5).reshape(n*h*d,-1)
    y = patches @ w.reshape(len(b),-1).T + b
    return np.maximum(y,0).reshape(n,h,d,-1).transpose(0,3,1,2)

def reference(x):
    y = conv(conv(x,w1,b1),w2,b2)
    pooled = y.reshape(len(x),32,4,8,4,8).mean((3,5))
    return pooled.reshape(len(x),512) @ w3.T + b3
