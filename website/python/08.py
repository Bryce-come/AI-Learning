# %% 04
# 使用课内模型的固定测试切分和等价 ONNX 算子图，浏览器内通过异步 ASGI 请求检查接口。
from fastapi import FastAPI, HTTPException
import lightgbm as lgb
import httpx
d = table("risk").drop(columns="y")
scale = np.load(DATA/"scale.npz",allow_pickle=False)
test = scale["test"]
def transform(rows):
    return ((rows.to_numpy()-scale["mean"])/scale["std"]).astype("float32")
x = transform(d.iloc[test])
model = lgb.Booster(model_str=(DATA/"risk.txt").read_text())
assert model.num_feature()==x.shape[1] and list(d.columns)==[f"f{i}" for i in range(6)]
native = model.predict(x,num_threads=1)
ort = (await predict_web(x)).ravel()
np.testing.assert_allclose(ort,native,atol=2e-5,rtol=1e-5)
j = int(np.argmin(abs(native-.5)))
raw = d.iloc[test[j]].to_dict()
api = FastAPI()
@api.post("/score")
async def score(payload:dict):
    features = payload.get("raw")
    if payload.get("version")!="v1" or not isinstance(features,dict) or set(features)!=set(d):
        raise HTTPException(422,"schema")
    if any(type(v) not in (int,float) or not -1e12<=v<=1e12 for v in features.values()):
        raise HTTPException(422,"value")
    z = transform(pd.DataFrame([features],columns=d.columns))
    return {"score":float((await predict_web(z))[0,0]),"version":"v1"}
async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api),base_url="http://test") as client:
    r = (await client.post("/score",json={"raw":raw,"version":"v1"})).json()
    assert (await client.post("/score",json={"raw":raw,"version":"v0"})).status_code==422
print(modelInfo)
print("派生标签",int(ort[j]>.5),"原生概率",native[j],"ONNX 概率",ort[j],"接口",r)
print("测试条数",len(native),"最大误差",max(abs(ort-native)))
assert np.array_equal(native>.5,ort>.5)
assert abs(r["score"]-native[j])<2e-5 and 0<r["score"]<1

# %% 07
# 逐步展开 GRU 并自动求导，保留三个滚动窗口，每个窗口默认训练 3 轮，原版 18 轮。
s = table("series")
raw = s[["pct","volume"]].to_numpy()
y = direction(raw[:,0])
preds = {name:[] for name in ["previous","GRU","blend"]}
gold = []
epochs = 3
for start in [180,210,240]:
    rng = np.random.default_rng(26)
    a = StandardScaler().fit(raw[:start]).transform(raw)
    def windows(ids):
        return np.stack([a[j-60:j] for j in ids])
    x = windows(range(60,start))
    target = y[60:start]
    params = cell_params(rng,2,10)+[rng.normal(0,.2,(10,3)),np.zeros(3)]
    def logits(p,x):
        return recurrent(x,p[:4])[:,-1]@p[4]+p[5]
    adam(params,lambda p:ce(logits(p,x),target),epochs,.025)
    p = softmax(logits(params,windows(range(start,start+30))))
    prev = y[start-1:start+29]
    aux = np.eye(3)[prev]*.7+.1
    preds["previous"].extend(prev)
    preds["GRU"].extend(p.argmax(1))
    preds["blend"].extend((.7*p+.3*aux).argmax(1))
    gold.extend(y[start:start+30])
fig,axes = plt.subplots(1,3,figsize=(8,3))
for ax,(name,out) in zip(axes,preds.items()):
    cm = confusion_matrix(gold,out,labels=[0,1,2])
    assert cm.sum()==90
    print(name,np.trace(cm)/90,"recall",(cm.diagonal()/cm.sum(1)).round(3))
    ax.imshow(cm,cmap="Blues",vmin=0,vmax=40)
    for (i,j),v in np.ndenumerate(cm):
        ax.text(j,i,str(v),ha="center",va="center",color="white" if v>21 else "black")
    ax.set(xticks=[0,1,2],yticks=[0,1,2],title=name,xlabel="Predicted")
axes[0].set_ylabel("Actual")
plt.tight_layout()
plt.show()
