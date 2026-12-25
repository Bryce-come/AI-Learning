# 浏览器版的可微算子。np 处理普通数组，anp 记录对参数的计算。
import autograd.numpy as anp
from autograd import grad, value_and_grad

def softmax(z, axis=-1):
    exp = anp.exp(z-anp.max(z, axis=axis, keepdims=True))
    return exp/anp.sum(exp, axis=axis, keepdims=True)

def logsoft(z):
    shifted = z-anp.max(z, axis=-1, keepdims=True)
    return shifted-anp.log(anp.sum(anp.exp(shifted), axis=-1, keepdims=True))

def ce(z, target, reduction="mean"):
    target = np.asarray(target).ravel()
    rows = np.flatnonzero(target != -100)
    if not len(rows):
        raise ValueError("没有可计分的目标")
    scores = logsoft(anp.reshape(z, (-1, z.shape[-1])))
    losses = -scores[rows, target[rows]]
    return anp.sum(losses) if reduction == "sum" else anp.mean(losses)

def sigmoid(z):
    return 1/(1+anp.exp(-z))

def adam(params, objective, steps, lr, clip=None, monitor=None):
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    backward = value_and_grad(objective)
    history = []
    for step in range(1, steps+1):
        loss, gradients = backward(params)
        norm = np.sqrt(sum((g*g).sum() for g in gradients))
        history.append((float(loss), float(norm)))
        for j, (w, g) in enumerate(zip(params, gradients)):
            if clip:
                g = g * min(1, clip/max(1e-12, norm))
            first[j] = .9*first[j] + .1*g
            second[j] = .999*second[j] + .001*g*g
            w -= lr * (first[j]/(1-.9**step))/(np.sqrt(second[j]/(1-.999**step))+1e-8)
        if monitor:
            monitor(params)
    return history
