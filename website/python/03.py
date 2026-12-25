# %% 01
# 用 NumPy 展开循环，逐步预测下一个字符。
s = "to be or not to be"
vocab = sorted(set(s))
ids = np.array([vocab.index(c) for c in s])
x,y = ids[:-1][None,:],ids[1:][None,:]
rng = np.random.default_rng(7)
E,W,R,V = [rng.normal(0,.2,shape) for shape in [(len(vocab),8),(8,12),(12,12),(12,len(vocab))]]
h = np.zeros((1,12))
rows = []
for token in x.T:
    h = np.tanh(E[token]@W+h@R)
    rows.append(h@V)
z = np.stack(rows,axis=1)
print(list(zip(s[:-1],s[1:]))[:5],z.shape)
print("平均交叉熵",ce(z,y))
assert np.array_equal(x[:,1:],y[:,:-1]) and z.shape[:2]==y.shape

# %% 03
# 用可微的门控方程对照五种模型。默认缩短到 8 轮和一个随机种子，可改回 30 轮及三个种子。
d = table("films")
tr,te = [0,1,3,4,5,7],[2,6]
v = {w:i+2 for i,w in enumerate(sorted({w for i in tr for w in d.text[i].split()}))}
rows = [[v.get(w,1) for w in s.split()] for s in d.text]
x = np.array([r+[0]*(max(map(len,rows))-len(r)) for r in rows])
y = d.positive.to_numpy(int)

def run(kind,bi,drop,seed):
    rng = np.random.default_rng(seed)
    p = [rng.normal(0,.2,(len(v)+2,8))]
    for _ in range(1+int(bi)):
        p.extend(cell_params(rng,8,12,kind))
    p.extend([rng.normal(0,.2,(12*(1+int(bi)),2)),np.zeros(2)])
    def logits(p,idx,train):
        tokens = x[idx]
        z = p[0][tokens]
        h = recurrent(z,p[1:5],kind,tokens!=0)[:,-1]
        if bi:
            back = recurrent(z[:,::-1],p[5:9],kind,tokens[:,::-1]!=0)[:,-1]
            h = anp.concatenate([h,back],axis=1)
        if train and drop:
            h = h*(rng.random(h.shape)>=drop)/(1-drop)
        return h@p[-2]+p[-1]
    adam(p,lambda ps:ce(logits(ps,tr,True),y[tr]),8,.02)
    return (logits(p,te,False).argmax(1)==y[te]).sum(),sum(w.size for w in p)
for kind,bi,drop in [("LSTM",False,0),("GRU",False,0),("LSTM",True,0),
                      ("GRU",True,0),("GRU",True,.5)]:
    print(kind,bi,drop,[run(kind,bi,drop,s) for s in (7,)])

# %% 04
# 用相同的 GRU 参数比较正向和双向，修改末尾输入，观察前四步。
rng = np.random.default_rng(9)
a = rng.normal(size=(1,5,3))
b = a.copy()
b[:,-1] += 5
fw,bw = [cell_params(rng,3,4) for _ in range(2)]
for bi in (False,True):
    def encode(x):
        f = recurrent(x,fw)
        return np.concatenate([f,recurrent(x[:,::-1],bw)[:,::-1]],axis=2) if bi else f
    diff = abs(encode(a)[:,:4]-encode(b)[:,:4])
    print(bi,diff.max())
    assert not diff[...,:4].any()
    if bi:
        assert diff[...,4:].max()>0

# %% 05
# 拆开 GRU 权重，与公共准备里的门控循环逐项对照。
rng = np.random.default_rng(73)
ps = cell_params(rng,3,4)
W,U,a,b = ps
x,h = rng.normal(size=(2,3)),rng.normal(size=(2,4))
xr,xz,xn = np.split(x@W+a,3,axis=1)
hr,hz,hn = np.split(h@U+b,3,axis=1)
r,z = sigmoid(xr+hr),sigmoid(xz+hz)
correct = z*h+(1-z)*np.tanh(xn+r*hn)
other = z*h+(1-z)*np.tanh(xn+(r*h)@U[:,-4:]+b[-4:])
print("最大误差",abs(correct-other).max())
np.testing.assert_allclose(correct,recurrent(x[:,None],ps,start=h)[:,0])
assert not np.allclose(correct,other)

# %% 06
# 逐步传递缓存，用有效长度掩码检查双向 GRU 的补齐不变性。
rng = np.random.default_rng(74)
x = rng.normal(size=(2,5,3))
fw,bw = [cell_params(rng,3,4) for _ in range(2)]
y = recurrent(x,fw)
cache,seq = None,[]
for col in np.split(x,5,axis=1):
    cache = recurrent(col,fw,start=cache)[:,0]
    seq.append(cache)
np.testing.assert_allclose(y,np.stack(seq,axis=1))
def final(x,lens):
    mask = np.arange(x.shape[1]) < np.array(lens)[:,None]
    return np.stack([recurrent(x,fw,valid=mask)[:,-1],
                     recurrent(x[:,::-1],bw,valid=mask[:,::-1])[:,-1]])
short = final(x,[3,5])
long = final(np.pad(x,((0,0),(0,3),(0,0))),[3,5])
np.testing.assert_allclose(short,long)
np.testing.assert_allclose(short[:,0:1],final(x[:1,:3],[3]))
print(short.shape,abs(short-long).max())

# %% 07
# 用 NumPy 比较原始分数、缩放和屏蔽之后的注意力权重。
q = np.array([[1.,0.]])
k = np.eye(2)
v = np.array([[10.],[20.]])
s = q@k.T/math.sqrt(2)
for z in [q@k.T,s,np.where([[False,True]],-np.inf,s)]:
    a = softmax(z)
    print(a,a@v)

# %% 08
# 显式计算四头投影、因果掩码和跨头合并，检查未来扰动与空输入。
rng = np.random.default_rng(4)
x = rng.normal(size=(2,5,64))
valid = np.arange(5)[None,:]<np.array([[5],[3]])
W = rng.normal(0,.1,(64,192))
O = rng.normal(0,.1,(64,64))
def attention(x,valid):
    B,T,D = x.shape
    assert D%4==0, '特征宽度必须能被头数整除'
    def heads(z):
        return z.reshape(B,T,4,D//4).swapaxes(1,2)
    q,k,v = map(heads,np.split(x@W,3,axis=-1))
    scores = q@k.swapaxes(-2,-1)/math.sqrt(q.shape[-1])
    lower = np.tri(T,dtype=bool)
    ok = lower & valid[:,None,None,:] & valid[:,None,:,None]
    masked = np.where(ok,scores,-np.inf)
    safe = np.where(ok.any(-1,keepdims=True),masked,0.)
    a = np.where(ok,softmax(safe),0.)
    y = (a@v).swapaxes(1,2).reshape(B,T,D)
    return y@O,a,ok
y,a,ok = attention(x,valid)
print(y.shape,a.shape,a[1,0].sum(-1))
assert np.allclose(a.sum(-1),valid[:,None,:])
assert not np.where(ok,0,a).any() and np.isfinite(y).all()
z = x.copy()
z[:,4] = 100
np.testing.assert_allclose(y[:,:4],attention(z,valid)[0][:,:4])
assert not attention(x,np.zeros_like(valid))[0].any()
fig,axes = plt.subplots(1,4,figsize=(10,2.6),layout="constrained")
for j,ax in enumerate(axes):
    ax.imshow(a[1,j],vmin=0,vmax=1,cmap="Blues")
    ax.set(title=f"Head {j+1}",xlabel="Key",ylabel="Query")
plt.show()

# %% 09
# 用四头自注意力、残差和前馈层重建不含 dropout 的编码器，检查置换对称性。
rng = np.random.default_rng(37)
x = rng.normal(size=(2,5,64))
W,O,A,B = [rng.normal(0,.1,s) for s in [(64,192),(64,64),(64,128),(128,64)]]
def norm(x):
    return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)
def layer(x):
    q,k,v = (u.reshape(2,5,4,16).swapaxes(1,2) for u in np.split(norm(x)@W,3,-1))
    r = softmax(q@k.swapaxes(-2,-1)/4)@v
    h = x+r.swapaxes(1,2).reshape(2,5,64)@O
    return h+np.maximum(norm(h)@A,0)@B
perm = [1,0,2,3,4]
angle = np.arange(5)[:,None]/10000**(np.arange(0,64,2)/64)
pos = np.stack([np.sin(angle),np.cos(angle)],-1).reshape(5,64)
for p in [0,pos]:
    u,v = layer(x+p).mean(1),layer(x[:,perm]+p).mean(1)
    print(abs(u-v).max())
    assert np.allclose(u,v,atol=1e-5)==isinstance(p,int)

# %% 10
# 用 Autograd 求第 2 个位置的输出对各行输入的梯度。
x = np.random.default_rng(84).normal(size=(4,3))
def influence(causal):
    def objective(x):
        scores = x@x.T/math.sqrt(3)
        if causal:
            scores = anp.where(np.triu(np.ones((4,4),bool),1),-np.inf,scores)
        result = softmax(scores)@x
        return anp.sum(result[1]**2)
    return np.linalg.norm(grad(objective)(x),axis=1)
a,b = influence(True),influence(False)
print(a,b)
assert not a[2:].any() and b[2:].min()>0

# %% 11
# 用数组标记三种任务的输入与标签，检查末尾结束符。
tokens = ["PAD","CLS","SEP","MASK","订单","已","发货","EOS"]
raw = np.array([1,4,5,6,2,0])
masked = raw.copy()
masked[2] = 3
labels = np.full_like(raw,-100)
labels[2] = raw[2]
print("MLM",masked,labels,raw!=0)
print("分类","物流",raw.shape)
seq = [4,5,6,7,0]
pairs = [(tokens[a],tokens[b]) for a,b in zip(seq[:-1],seq[1:]) if b!=0]
print(pairs)
assert pairs[-1]==("发货","EOS") and (labels!=-100).sum()==1

# %% 12
# 用 NumPy 的稳定排序和随机采样对照温度、Top-K 和 Top-P。
def decode(logits,temp=1,k=None,p=1):
    if logits.ndim!=1 or not logits.size or not np.isfinite(logits).all():
        raise ValueError("需要有限的非空一维分数")
    if not math.isfinite(temp) or temp<=0 or not 0<p<=1 or (k is not None and (type(k) is not int or k<1)):
        raise ValueError("无效采样条件")
    idx = np.argsort(-logits,kind="stable")
    s = logits[idx]/temp
    if k is not None:
        s[k:] = -np.inf
    pr = softmax(s)
    if p<1:
        pr *= np.r_[0,pr[:-1].cumsum()]<p
    return (pr/pr.sum())[np.argsort(idx)]
z = np.array([2.,1.5,.5,-.5])
out = []
for cfg in [{},{"temp":.3},{"temp":1.2},{"k":2},{"p":.8}]:
    p = decode(z,**cfg)
    print(cfg,p,np.random.default_rng(11).choice(len(p),6,p=p))
    assert p.argmax()==0 and np.isclose(p.sum(),1.)
    out.append(p)
pd.DataFrame(out,index=["Base","Cold","Warm","K=2","P=.8"]).plot.bar(
    figsize=(7,3.4),rot=0,ylabel="Probability")
plt.tight_layout()
plt.show()

# %% 13
# 通过有效位置的最大下标读取最后一次预测，单独排除全空行。
mask = np.array([[1,1,0,0],[0,0,1,1],[0,0,0,0]],bool)
last = np.where(mask,np.arange(mask.shape[1]),-1).max(1)
logits = np.arange(3*4*5).reshape(3,4,5)
ok = last>=0
rows = logits[ok,last[ok]]
print(last,rows)
assert last.tolist()==[1,3,-1] and rows[:,0].tolist()==[5,35]
