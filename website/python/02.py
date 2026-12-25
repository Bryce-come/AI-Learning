# %% 10
# 用字符 n-gram 与负采样训练小词表，采用 CRC32 分桶。原版使用 Gensim FastText。
en = ["natural language processing is fascinating", "word embeddings capture semantic meaning",
      "king queen man woman royalty", "similar words have close vectors",
      "machine learning models learn patterns"]
ft = train_vectors([s.split() for s in en], dim=32, epochs=50, subwords=True)
print("词、整词入表、可取向量、形状、与 learn 的余弦")
for token in ["learn", "learners", "qzxqzx"]:
    x = ft[token]
    print(token, token in ft.key_to_index, bool(np.isfinite(x).all() and x.size==ft.vector_size), x.shape, round(float(unit(x)@unit(ft["learn"])),3))
print("子词桶占用字节",ft.buckets.nbytes)

# %% 15
# 用 NumPy 手算卷积和池化，反向时把梯度沿最大值的位置传回。
x = np.array([[1.,2,0,0],[0,1,2,0],[1,0,1,2],[0,1,0,1]])
w = np.array([[1.,-1.],[0.,1.]])
windows = np.lib.stride_tricks.sliding_window_view
h = (windows(x,w.shape)*w).sum((2,3))
patches = windows(np.maximum(h,0),(2,2))
y = patches.max((2,3))
dh = np.zeros_like(h)
for ij in np.ndindex(y.shape):
    row,col = np.unravel_index(patches[ij].argmax(), (2,2))
    dh[ij[0]+row,ij[1]+col] += y[ij]>0
dx = np.zeros_like(x)
for i,j in np.ndindex(h.shape):
    dx[i:i+2,j:j+2] += dh[i,j]*w
print("卷积\n",h,"\n池化\n",y,"\n输入梯度\n",dx)
assert h.shape==(3,3) and y.shape==(2,2)

# %% 18
# 用 Autograd 求同一批样本的梯度，按整体范数裁剪后执行一次 SGD。
X, mask, Y, params = tiny_batch()
def loss_fn(p):
    W,R,b,V,c = p
    h = np.zeros((len(Y),2))
    for x,keep in zip(X,mask):
        h = anp.where(keep,anp.tanh(x@W+h@R+b),h)
    return ce(h@V+c,Y.argmax(1))

def flat(ps):
    return np.concatenate([x.ravel() for x in ps])

before = flat(params)
print("前向两次",loss_fn(params),loss_fn(params))
g = grad(loss_fn)(params)
assert np.array_equal(before,flat(params))
norm = np.linalg.norm(flat(g))
clipped = [x*min(1,.05/max(norm,1e-12)) for x in g]
print("dW[0,0]",g[0][0,0],"裁剪前",norm,"裁剪后",np.linalg.norm(flat(clipped)))
for w,dw in zip(params,clipped):
    w -= .1*dw
change = np.linalg.norm(flat(params)-before)
print("参数差",change,"更新后损失",loss_fn(params))
assert change>0

# %% 19
# 用可微数组显式展开循环，按有效位置更新隐藏状态，训练和评估沿用原切分。
d = read("reviews_zh").drop_duplicates("text").reset_index(drop=True)
tr,te = train_test_split(np.arange(len(d)),test_size=.25,random_state=42,stratify=d.positive)
rows = [jieba.lcut(s)[:5] for s in d.text]
assert all(rows), "分词后不能为空"
vocab = {w:i+2 for i,w in enumerate(sorted({w for i in tr for w in rows[i]}))}
ids = np.array([[vocab.get(w,1) for w in row]+[0]*(5-len(row)) for row in rows])
y = d.positive.to_numpy(int)
rng = np.random.default_rng(42)
params = [rng.normal(0,.16,shape) for shape in [(len(vocab)+2,8),(8,16),(16,16),(16,),(16,2),(2,)]]
def predict(idx,p):
    E,W,U,b,V,c = p
    h = np.zeros((len(idx),16))
    for col in ids[idx].T:
        h = anp.where(col[:,None]!=0,anp.tanh(E[col]@W+h@U+b),h)
    return h@V+c

history = adam(params,lambda p:ce(predict(tr,p),y[tr]),100,.025,clip=1.)
print("训练答对",(predict(tr,params).argmax(1)==y[tr]).sum(),"/",len(tr))
pred = predict(te,params).argmax(1)
print(history[0],history[-1])
print(confusion_matrix(y[te],pred,labels=[0,1]))
print(pd.DataFrame({"句子":d.text.iloc[te],"真实":y[te],"预测":pred}))
plt.figure(figsize=(8,3.6))
plt.semilogy(history)
plt.legend(["Mean cross-entropy","Gradient norm before clipping"])
plt.xlabel("Step")
plt.show()
