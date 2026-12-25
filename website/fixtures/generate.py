"""Re-export with the original part 07 and 08 dependencies from the repo root."""
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h, numpy_helper
from onnxmltools.convert.common.data_types import FloatTensorType
import onnxmltools

dest = Path(__file__).resolve().parent

def setup(part):
    book = json.loads(Path(f"part-{part}/exercises.ipynb").read_text(encoding="utf-8"))
    cell = next(c for c in book["cells"] if c["cell_type"] == "code")
    scope = {}
    exec("".join(cell["source"]), scope)
    return scope

net, session, model = setup("07")["export_pair"]()
onnx.save(model, dest / "cnn.onnx")
np.savez(dest / "cnn.npz", *[v.detach().numpy() for v in net.parameters()])
(dest / "ops.json").write_text(json.dumps([node.op_type for node in model.graph.node]), encoding="utf8")

# Lower the fitted binary TreeEnsembleClassifier to standard ONNX operators.
# The WebAssembly build does not need the optional ai.onnx.ml operator set.
d, x, y, (_, _, test), scale, clf = setup("08")["risk_fit"]()
(dest / "risk.txt").write_text(clf.booster_.model_to_string(),encoding="utf8")
np.savez(dest / "scale.npz", mean=scale.mean_, std=scale.scale_, test=test)
original = onnxmltools.convert_lightgbm(clf, initial_types=[("features",FloatTensorType([None,6]))], target_opset=15)
nodes, constants = [], []
def const(value):
    name = f"c{len(constants)}"
    constants.append(numpy_helper.from_array(np.array(value), name))
    return name

def op(kind, *inputs, out=None, **attrs):
    name = out or f"o{len(nodes)}"
    nodes.append(h.make_node(kind, list(inputs), [name], **attrs))
    return name

cols = [op("Gather","features",const(np.int64(j)),axis=1) for j in range(6)]
def tree(node):
    if "leaf_value" in node:
        return const(np.float32(node["leaf_value"]))
    assert node["decision_type"] == "<="
    v = node["threshold"]
    threshold = np.float32(v)
    if threshold>v:
        threshold = np.nextafter(threshold, np.float32(-np.inf))
    choose = op("LessOrEqual", cols[node["split_feature"]], const(threshold))
    return op("Where", choose, tree(node["left_child"]), tree(node["right_child"]))

scores = [tree(t["tree_structure"]) for t in clf.booster_.dump_model()["tree_info"]]
prob = op("Sigmoid", op("Sum", *scores), out="probability")
spec = lambda name,dims: h.make_tensor_value_info(name,onnx.TensorProto.FLOAT,dims)
graph = h.make_graph(nodes,"risk",[spec("features",["batch",6])],[spec(prob,["batch"])],constants)
model = h.make_model(graph,opset_imports=[h.make_opsetid("",15)],ir_version=8)
onnx.checker.check_model(model)
onnx.save(model, dest/"risk.onnx")
def run(model,name):
    return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run([name],{"features":x[test]})[0]
native = clf.booster_.predict(x[test])
raw = run(original,"probabilities")
np.testing.assert_allclose([r[1] for r in raw],native,atol=2e-5)
np.testing.assert_allclose(run(model,prob),native,atol=2e-5)
print("Verified native, original export and portable graph", len(test))
