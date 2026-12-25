# %% 06
# 对同一张相似度表沿两个不同方向归一化。
i,t = aligned()
s = i@t[:2].T/.25
p,q = softmax(s,1),softmax(s.T,1)
print(p.argmax(1),q.argmax(1))
assert p.shape==(3,2) and q.shape==(2,3) and not np.allclose(p.T,q)
fig,axes = plt.subplots(1,2,figsize=(7,3))
for ax,z,title in zip(axes,[p,q],["Image to text","Text to image"]):
    ax.imshow(z,cmap="Blues",vmin=0,vmax=1)
    for (a,b),v in np.ndenumerate(z):
        ax.text(b,a,f"{v:.2f}",ha="center",va="center",color="white" if v>.6 else "black")
    ax.set(xticks=range(z.shape[1]),yticks=range(z.shape[0]),title=title)
plt.tight_layout()
plt.show()

# %% 07
# 对比双向交叉熵、打乱配对和重复标签。
i,t = aligned()
s = i@t.T/.2
def loss(a):
    goal = np.arange(len(a))
    return (ce(a,goal)+ce(a.T,goal))/2
p = softmax(s[0])[0]
extra = softmax(np.r_[s[0],s[0,:1]])
other = np.roll(s,1,1)
print(loss(s),loss(other),p,extra[0])
assert loss(s)<loss(other) and np.isclose(extra[0],p/(1+p))
