from js import infer, modelInfo

async def predict_web(x):
    values = np.ascontiguousarray(x,dtype="float32").ravel()
    result = await infer(values, list(x.shape))
    return np.array(result.to_py(), copy=True).reshape((len(x),-1))
