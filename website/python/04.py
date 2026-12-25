# %% 02
# 用 NumPy 把答案标签向左对齐到预测位置。
ids = np.array([[1,2,3,4,5,6,0]])
labels = np.array([[-100,-100,-100,4,5,6,-100]])
rows = np.c_[labels[:,1:]!=-100,False]
mask = np.vstack([ids!=0,labels!=-100,rows])
print(mask.astype(int))
assert np.flatnonzero(rows[0]).tolist()==[2,3,4]
fig,ax = plt.subplots(figsize=(8,2.5),layout="constrained")
ax.imshow(mask,cmap="GnBu",aspect="auto")
ax.set_xticks(range(7),["Sys","User","Start","A1","A2","EOS","PAD"])
ax.set_yticks(range(3),["Input","Label","Loss row"])
plt.show()

# %% 03
# 对前缀均值模型分别求 logits 梯度和输入梯度。
rng = np.random.default_rng(8)
x,W = rng.normal(size=(1,7,4)),rng.normal(size=(4,7))
prefix = np.tri(7)/np.arange(1,8)[:,None]
lab = np.array([[-100,-100,-100,4,5,6,-100]])
def predict(x):
    return (prefix@x[0]@W)[None]
def loss(z):
    return ce(z[:,:-1],lab[:,1:])
z = predict(x)
direct = -logsoft(z)[0,[2,3,4],[4,5,6]].mean()
np.testing.assert_allclose(loss(z),direct)
dz = grad(loss)(z)
dx = grad(lambda a:loss(predict(a)))(x)
print(loss(z),np.linalg.norm(dz,axis=2),np.linalg.norm(dx,axis=2))
assert not dz[0,:2].any() and np.linalg.norm(dx[0,0])>0

# %% 06
# 用手写 GRU 和 Autograd 训练两条回答，忽略提示词与补齐位置。
rng = np.random.default_rng(114)
d = table("instructions").iloc[[0,7]]
vocab = ["<pad>","<user>","<assistant>","<eos>"]+sorted(set("".join(d.question+d.answer)))
ids = {w:i for i,w in enumerate(vocab)}
xs,ys = [],[]
for q,a in zip(d.question,d.answer):
    prompt = [1]+[ids[w] for w in q]+[2]
    reply = [ids[w] for w in a]+[3]
    xs.append(prompt+reply)
    ys.append([-100]*len(prompt)+reply)
length = max(map(len,xs))
x = np.array([r+[0]*(length-len(r)) for r in xs])
y = np.array([r+[-100]*(length-len(r)) for r in ys])
print([[vocab[t] for t in row if t>=0] for row in y])
assert (y[:,1:]!=-100).sum(1).tolist()==[3,6]
p = [rng.normal(0,.3,(len(vocab),12)),*cell_params(rng,12,20),rng.normal(0,.2,(20,len(vocab))),np.zeros(len(vocab))]
def objective(p):
    states = recurrent(p[0][x],p[1:5])
    z = anp.dot(states,p[-2])+p[-1]
    return ce(z[:,:-1],y[:,1:])
start = objective(p)
adam(p,objective,40,.04)
print("训练前后",start,objective(p))
assert objective(p)<start*.1

# %% 07
# 对两条长短不同的序列分别比较整批、按词元加权和逐句平均的梯度。
target = np.array([[1,-100,-100],[0,1,0]])
z = np.random.default_rng(115).normal(size=(2,3,2))
whole = grad(lambda z:ce(z,target))(z)
weighted = grad(lambda z:sum(ce(z[i],t,"sum") for i,t in enumerate(target))/(target!=-100).sum())(z)
naive = grad(lambda z:sum(ce(z[i],t) for i,t in enumerate(target))/2)(z)
print(abs(whole-weighted).max(),abs(whole-naive).max())
np.testing.assert_allclose(whole,weighted)
assert not np.allclose(whole,naive)

# %% 08
# 只让 A、B 参与求导，独立检查零初始化后的两次梯度。
rng = np.random.default_rng(4)
x,W = rng.normal(size=(8,5)),rng.normal(size=(3,5))
base = W.copy()
p = [rng.normal(0,.1,(2,5)),np.zeros((3,2))]
def loss(p):
    A,B = p
    return anp.mean((x@(W+2*B@A).T)**2)
for step in range(2):
    g = grad(loss)(p)
    print(step,loss(p),np.linalg.norm(g[0]),np.linalg.norm(g[1]))
    assert (np.linalg.norm(g[0])==0)==(step==0)
    p = [w-.1*dw for w,dw in zip(p,g)]
    assert np.array_equal(W,base)

# %% 09
# 同一教师矩阵，使用手写 Adam 和自动求导比较秩一、二、四与全量更新。
rng = np.random.default_rng(6)
X,W = rng.normal(size=(160,12)),rng.normal(size=(8,12))
Y = X@(W+rng.normal(size=(8,2))@rng.normal(size=(2,12))).T
fig,ax = plt.subplots(figsize=(7,3.5),layout="constrained")
for r in [1,2,4,0]:
    p = [rng.normal(0,.1,(r,12)),np.zeros((8,r))] if r else [W.copy()]
    def predict(p):
        return X@(W+p[1]@p[0] if r else p[0]).T
    def valid(p):
        return np.mean((predict(p)[128:]-Y[128:])**2)
    line = [valid(p)]
    adam(p,lambda p:anp.mean((predict(p)[:128]-Y[:128])**2),
         200,.05,monitor=lambda p:line.append(valid(p)))
    print(r,sum(w.size for w in p),line[-1])
    ax.semilogy(line,label=f"rank {r}" if r else "full")
ax.set(xlabel="Updates",ylabel="Held-out MSE")
ax.legend()
plt.show()

# %% 10
# 用安全的数值归档读写适配器，再检查正确与错误基座的误差。
from io import BytesIO
rng = np.random.default_rng(9)
W,A,B,x = [rng.normal(size=s) for s in [(3,5),(2,5),(3,2),(4,5)]]
buf = BytesIO()
np.savez(buf,A=A,B=B,alpha=8,r=2,base="v1")
buf.seek(0)
with np.load(buf,allow_pickle=False) as p:
    assert p["base"]=="v1" and p["A"].shape[0]==p["r"]
    s = p["alpha"]/p["r"]
    merged = W+s*p["B"]@p["A"]
y = x@W.T+s*(x@A.T)@B.T
np.testing.assert_allclose(y,x@merged.T)
print("错基座误差",abs(y-x@(merged+.2).T).max())
assert not np.allclose(y,x@(merged+.2).T)

# %% 11
# 直接用 NumPy 奇异值分解验证最低重建误差。
w = np.diag([5.,2.,0.])
u,s,vt = np.linalg.svd(w,full_matrices=False)
approx = (u[:,:1]*s[:1])@vt[:1]
err = w-approx
np.testing.assert_allclose((err**2).sum(),(s[1:]**2).sum())
for scale in [1.,10.]:
    x = np.diag([1.,scale,1.])
    print(scale,(err**2).sum(),((x@err.T)**2).sum())
assert (err**2).sum()==4

# %% 12
# 量化矩阵不参与求导，只更新旁路上的低秩因子。
rng = np.random.default_rng(124)
w = rng.normal(size=(6,8))
scale = abs(w).max()/7
code = np.clip(np.rint(w/scale),-7,7).astype(np.int8)
saved = code.copy()
x = rng.normal(size=(64,8))
p = [rng.normal(0,.05,(2,8)),np.zeros((6,2))]
def objective(p):
    a,b = p
    frozen = code.astype(float)*scale
    return anp.mean((x@frozen.T+(x@a.T)@b.T-x@w.T)**2)
first = objective(p)
adam(p,objective,80,.02)
print(first,objective(p))
assert np.array_equal(code,saved) and objective(p)<first

# %% 13
# 用成对差值和稳定的对数损失更新奖励权重。
g = np.array([[1.,1.,0.],[1.,1.,0.]])
b = np.array([[0.,1.,1.],[0.,1.,0.]])
w = np.zeros(3)
def loss(w):
    return anp.mean(anp.logaddexp(0,-(g-b)@w))
for _ in range(30):
    w -= .25*grad(loss)(w)
print(loss(w),w)
assert w[0]>0 and w[1]==0 and w[2]<0

# %% 14
# 比较优势不同、相同和只有一个样本时的策略梯度。
for rs in [[3.,1.],[2.,2.],[4.]]:
    r = np.array(rs)
    logits = np.zeros((len(r),2))
    adv = r-r.mean()
    def loss(x):
        return -anp.mean(adv*logsoft(x)[:,0])
    g = grad(loss)(logits)
    print(rs,loss(logits),g)
    assert bool(np.linalg.norm(g)>0)==(len(set(rs))>1)

# %% 15
# 用移位和掩码保留回答的条件对数概率，再求每个位置的梯度。
ids = np.array([[1,2,3,4,5,6,0]])
z = np.zeros((1,7,8))
target = ids[:,1:]
keep = (np.arange(6)[None,:]>=3-1)&(target!=0)
assert keep.sum(1).min()>0
def seq(z):
    lp = logsoft(z)[0,np.arange(6),target[0]]
    return anp.sum(lp*keep)
print(seq(z),np.linalg.norm(grad(seq)(z),axis=2))
assert math.isclose(seq(z),-3*math.log(8),rel_tol=1e-6)

# %% 17
# 用不可变的参考副本构造偏好差，检查一步更新方向。
theta = np.zeros(2)
ref = theta.copy()
ref.setflags(write=False)
def pair_loss(t):
    delta = logsoft(t)-logsoft(ref)
    return anp.logaddexp(0,-.5*(delta[0]-delta[1]))
before = pair_loss(theta)
theta -= grad(pair_loss)(theta)
print(before,pair_loss(theta),softmax(theta))
assert theta[0]>theta[1] and pair_loss(theta)<before
assert np.array_equal(ref,np.zeros(2))
