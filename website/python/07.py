# %% 02
# 用 NumPy 实现对称 int8 量化，保留逐行与逐张量对照。
w = np.array([[.02,.04,-.03],[9.,-.12,.25],[0.,0.,0.]],dtype="float32")
def quant(w,per_row):
    peak = abs(w).max(1,keepdims=True) if per_row else abs(w).max()
    scale = np.where(peak>0,peak/127,np.ones_like(peak))
    q = np.clip(np.rint(w/scale),-127,127).astype("int8")
    return q,scale,q.astype("float32")*scale
for per in (False,True):
    q,s,restored = quant(w,per)
    print(per,q.tolist(),np.mean((restored-w)**2),q.nbytes+s.nbytes)
    assert (abs(restored-w) <= s/2+1e-6).all()

# %% 03
# 用 NumPy 显式实现掩码和固化，统计数组字节数，省去序列化开销。
net,_,_,xt,yt = digit_model()
p = copy.deepcopy(net)
before = size(p)
keep = mask(p[0])
effective = p[0]*keep
a = predict([effective,*p[1:]],xt)
print("原始、带掩码",before,size(p)+keep.nbytes)
p[0] *= keep
print(p[0].shape,np.count_nonzero(p[0]),size(p))
assert np.array_equal(effective,p[0]) and np.allclose(a,predict(p,xt))
assert p[0].shape == net[0].shape

# %% 04
# 前三种直接做浮点推理。第四种按输出通道存 int8，每次计时包含还原为浮点的开销。
net,_,_,xt,yt = digit_model()
sparse = copy.deepcopy(net)
m = mask(np.r_[net[0].ravel(),net[2].ravel()])
for j,keep in zip([0,2],np.split(m,[net[0].size])):
    sparse[j] *= keep.reshape(sparse[j].shape)
keep = np.argsort(np.linalg.norm(net[0],axis=0))[-45:]
thin = [net[0][:,keep].copy(),net[1][keep],net[2][keep],net[3]]
def pack(w):
    peak = np.max(abs(w),axis=0,keepdims=True)
    scale = np.where(peak>0,peak/127,np.ones_like(peak))
    return np.clip(np.rint(w/scale),-127,127).astype("int8"),scale

q1,s1 = pack(net[0])
q2,s2 = pack(net[2])
packed = [q1,s1,net[1],q2,s2,net[3]]
def unpack():
    return [q1*s1,net[1],q2*s2,net[3]]
rows = []
for name,stored in {"dense":net,"zeros":sparse,"thin":thin,"int8+restore":packed}.items():
    def weights():
        return unpack() if name=="int8+restore" else stored
    p = weights()
    ws = p[::2]
    n,nz = sum(w.size for w in ws),sum(np.count_nonzero(w) for w in ws)
    acc = (predict(p,xt).argmax(1)==yt).mean()
    med,p95 = measure(lambda:predict(weights(),xt[:32]))
    rows.append([name,n,nz,1-nz/n,size(stored),acc,med,p95])
print(pd.DataFrame(rows,columns=["name","n","nz","s","bytes","acc","p50","p95"]).round(4))
assert rows[0][1]==rows[1][1] and rows[2][1]<rows[0][1]
assert rows[3][4]<rows[0][4] and np.isfinite(predict(unpack(),xt)).all()

# %% 05
# 使用自动求导与手写 SGD，每步更新后重新施加掩码。
net,x,y,xt,yt = digit_model()
for pruned in [False,True]:
    p = copy.deepcopy(net)
    keep = mask(p[0]) if pruned else np.ones_like(p[0])
    p[0] *= keep
    def correct():
        return int((predict(p,xt).argmax(1)==yt).sum())
    base = correct()
    for j in range(0,len(x),64):
        gradients = grad(lambda q:ce(predict(q,x[j:j+64]),y[j:j+64]))(p)
        for w,g in zip(p,gradients):
            w -= .02*g
        p[0] *= keep
    print(pruned,base,correct(),len(yt))
    assert np.count_nonzero(p[0][keep==0])==0

# %% 06
# 用 Autograd 对学生网络求导，教师概率在计算图外固定。
teacher,x,y,_,_ = digit_model()
frozen = copy.deepcopy(teacher)
student = mlp(np.random.default_rng(23),16)
temp = 3
p = softmax(predict(teacher,x[:32])/temp)
def objective(weights):
    logits = predict(weights,x[:32])
    soft = anp.sum(p*(anp.log(p)-logsoft(logits/temp)))/len(p)
    return .4*ce(logits,y[:32])+.6*temp**2*soft
loss,grads = value_and_grad(objective)(student)
print(loss,np.linalg.norm(grads[0]))
assert all(np.array_equal(a,b) for a,b in zip(frozen,teacher))
assert len(grads)==len(student) and np.linalg.norm(grads[0])>0

# %% 07
# 加载原课网络导出的 ONNX，在浏览器中检查接口并实际传入错误布局。导出步骤见原版。
spec = json.loads(modelInfo)
print(spec)
print(json.loads((DATA/"ops.json").read_text()))
assert spec["shape"]==["batch",3,32,32]
try:
    await predict_web(np.zeros((1,32,32,3),np.float32))
except Exception as exc:
    assert "dimension" in str(exc).lower(), "失败原因不是维度错误"
    print("拒绝 NHWC",str(exc)[:250])
else:
    raise AssertionError("错误布局未被拒绝")
assert (await predict_web(np.zeros((1,3,32,32)))).shape==(1,10)

# %% 08
# 用同一份卷积权重比较 NumPy 前向计算与 ONNX Runtime Web。
rng = np.random.default_rng(23)
rows = []
for b in [1,4,8,16]:
    x = rng.standard_normal((b,3,32,32),dtype=np.float32)
    ref = reference(x)
    test = await predict_web(x)
    assert ref.shape==test.shape==(b,10) and np.isfinite(test).all()
    d = ref.astype(float)-test
    assert (d*d).mean()<1e-5
    rows.append([b,np.sqrt((d*d).mean()),abs(d).max(),(ref.argmax(1)!=test.argmax(1)).sum()])
    np.testing.assert_allclose(test,ref,rtol=1e-4,atol=1e-5)
errors = pd.DataFrame(rows,columns=["batch","RMS","max","flips"]).set_index("batch")
print(errors)
errors[["RMS","max"]].plot.bar(rot=0,figsize=(6,3),color=["#037971","#d27a48"])
plt.ylabel("Logit difference")
plt.tight_layout()
plt.show()

# %% 10
# 比较 NumPy 与 ONNX Runtime Web，含跨语言拷贝。预热 1 次，默认测 5 次，计时仅供本机观察。
rng = np.random.default_rng(23)
rows = []
repeats = 5
async def baseline(x):
    return reference(x)
for j,b in enumerate([1,4,8,16]):
    x = rng.standard_normal((b,3,32,32),dtype=np.float32)
    methods = [("numpy",baseline),("ort-web",predict_web)]
    for name,call in methods[::1 if j%2==0 else -1]:
        await call(x)
        values = []
        for _ in range(repeats):
            start = perf_counter_ns()
            await call(x)
            values.append((perf_counter_ns()-start)/1e6)
        med,p95 = np.percentile(values,[50,95])
        rows.append([name,b,med,p95,med/b,1000*b/med if med else np.nan])
times = pd.DataFrame(rows,columns=["engine","batch","p50","p95","ms_each","samples_s"])
print(times.round(4))
fig,axes = plt.subplots(1,2,figsize=(8,3.2))
for ax,field,label in zip(axes,["p50","samples_s"],["Batch (ms)","Samples / second"]):
    times.pivot(index="batch",columns="engine",values=field).plot(ax=ax,marker="o")
    ax.set(ylabel=label,xticks=[1,4,8,16])
plt.tight_layout()
plt.show()
