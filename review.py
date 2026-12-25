"""运行仓库内的课程实验并对重要边界条件复测。使用方法见 REVIEW.md。"""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
COUNTS = (16, 19, 18, 17, 14, 18, 13, 17)


def expect_value_error(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("未拒绝非法输入")


def sources(part):
    folder = ROOT / f"part-{part:02}"
    book = json.loads((folder / "exercises.ipynb").read_text(encoding="utf-8-sig"))
    cells = [c for c in book["cells"] if c["cell_type"] == "code"]
    doc = (folder / "README.md").read_text(encoding="utf-8-sig")
    code = [s.strip() for s in re.findall(r"^```python\n(.*?)^```", doc, re.S | re.M)]
    assert len(code) == COUNTS[part-1] + 1
    assert code == ["".join(c["source"]).strip() for c in cells], folder
    for c in cells:
        assert c["execution_count"] is None and not c["outputs"]
    return code


def extra(part, run):
    """每个 run 都会重新执行本篇准备和指定题目，不继承前一题的变量。"""
    import numpy as np

    if part == 1:
        scores = run(1)
        parse = scores["parse_score"]
        assert parse(0) == (0.0, "有效")
        for value in (True, np.bool_(False), [60], "not-a-number"):
            assert parse(value)[1] == "格式错误"
        for value in ("nan", "inf", -0.01, 100.01):
            assert parse(value)[1] == "越界"
        assert scores["grade"](59.9999) == "F"
        evaluate = run(14)["evaluate"]
        prob = np.array([.8, .5, .2])
        assert evaluate([1,0,1], prob, .5) == (0,1,1,1,11)
        assert evaluate([1,0,1], prob, np.inf) == (1,0,2,0,20)
    elif part == 2:
        q = run(5)
        assert q["retrieve"]("") == q["retrieve"](q["q"], 0) == []
        assert len(q["retrieve"](q["q"], 100)) == 2
        q = run(17)
        wrong = q["backward"](True)
        assert max(np.max(abs(a-b)) for a,b in zip(q["num"],wrong)) > 1e-5
        mask = q["mask"]
        q["X"][~np.broadcast_to(mask,q["X"].shape)] = 777
        for a,b in zip(q["backward"](),q["num"]):
            np.testing.assert_allclose(a, b, atol=1e-8)
    elif part == 3:
        q = run(12)
        torch, decode = q["torch"], q["decode"]
        # 第一项已达到 p 时不应再多留一个。p=1 不应丢失非零尾项。
        assert decode(torch.zeros(4), p=.5).tolist() == [.5,.5,0.,0.]
        assert decode(torch.tensor([0.,-30.]), p=1)[1] > 0
        expect_value_error(decode, torch.tensor([float("nan")]))
        q = run(8)
        x, valid = q["x"], q["valid"]
        changed = x.clone()
        changed[:, 2:] = -37
        torch.testing.assert_close(q["attention"](changed,valid)[0][:,:2], q["y"][:,:2])
        q = run(17)
        assert q["pred"].tolist() == [1,2,0,7,9,7,0,1]
    elif part == 4:
        pack = run(4)["pack"]
        for width in range(3, 16):
            ids, mask, labels = pack([1]*20, [3], width)
            assert len(ids) == len(mask) == len(labels) == width
            assert labels[-2:] == [3, 6] and set(labels[:-2]) == {-100}
        expect_value_error(pack, [1], [2], 2)
        q = run(7)
        assert (q["whole"]-q["naive"]).abs().max() > .01
        q = run(16)
        rows = q["table"]("preference").set_index("id")
        f = q["delta"]
        np.testing.assert_allclose([f(rows.loc["length"],v) for v in (False,True)], [.4,-.2])
    elif part == 5:
        feasible = run(1)["feasible"]
        assert feasible(30,18,12,20,30) == []
        assert feasible(30,18,15,20,30) == [9]
        expect_value_error(feasible, 30,18,15,2.5,3)
        windows = run(6)["windows"]
        for n in (0,1,199,200,201,350,351,500):
            chunks = list(windows("x"*n))
            assert len(chunks) == (0 if not n else 1+max(0,n-200+149)//150)
            assert {k for a,b,_ in chunks for k in range(a,b)} == set(range(n))
        expect_value_error(list, windows("x",5,5))
        q = run(9)
        m = q["m"].copy()
        m.loc[m.id=="r2","text"] = "R-17 退课申请限开课前三天办理"
        assert q["answer"](m,"R-17")[1] is None
        q = run(10)
        assert np.isclose(q["res"].query("M==1 and mode=='rrf'").recall5.mean(), 5/6)
    elif part == 6:
        q = run(3)
        assert q["move"]("A","again",1,0,0) == "STALE_OR_TAKEN"
        assert q["move"]("A","bad",1,True,1) == "INVALID"
        assert q["rooms"]["A"] == [(0,0)]
        quote = run(4)["quote"]
        expect_value_error(quote, "2025-03-07 25:20",2,False)
        assert quote("2025-03-07 19:00",3,True) == 155
        compact = run(10)["compact"]
        for raw in [b"code,PRICE\nH,NaN", b"code,PRICE\nH,1\nH,2", b"code,PRICE\nA,2"]:
            assert not compact(raw,"H")["ok"]
        q = run(17)
        train, test = q["history"]()
        rec = q["recommend"]
        assert rec(train,"u1",.6).index.tolist() == ["C","E"]
        assert rec(train,"u4",1).empty and rec(train,"u6").empty
        assert len(test)==6 and not train.duplicated(["user","item"]).any()
    elif part == 7:
        q = run(4)
        rows = q["rows"]
        assert [row[1] for row in rows[:3]] == [50816,50816,35730]
        assert abs(rows[1][3]-.3)<1e-4
        q = run(8)
        assert q["errors"].index.tolist() == [1,4,8,16]
        assert q["errors"]["max"].max()<1e-4
        q = run(12)
        with q["TestClient"](q["api"]["create_app"](lambda _: "ok")) as c:
            for body in [{}, {"text":"x"*257}, {"text":"x","extra":1}]:
                assert c.post("/ask",json=body).status_code == 422
            assert c.get("/ready").status_code == 200
    elif part == 8:
        q = run(4)
        assert np.isfinite(q["ort"]).all() and ((q["ort"]>=0)&(q["ort"]<=1)).all()
        with q["TestClient"](q["api"]) as c:
            bad = q["raw"].copy()
            bad.pop("f1")
            for features in (bad,{**q["raw"],"f1":True},{**q["raw"],"f1":"oops"}):
                assert c.post("/score",json={"version":"v1","raw":features}).status_code == 422
        q = run(8)
        for extra_scores in ([0,0,0],[1.,np.nan,0.],[1.],["bad",0.,0.],[8.,1.,1.]):
            assert q["blend"](q["base"],extra_scores,True)[1] == "invalid"
        q = run(13)
        a = q["a"]
        daily = q["daily"]
        expect_value_error(daily,a.assign(capacity=0))
        expect_value_error(daily,q["pd"].concat([a,a]))
        assert daily(a.assign(prediction=a.power)).iloc[0] == 1
        z = q["table"]("solar")
        expect_value_error(q["solar_features"],z.drop(index=3))
        q = run(17)
        assert q["search"](["a","a","x"],"a",1)==[0]


def check(part):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = lambda *args, **kwargs: plt.close("all")
    blocks = sources(part)

    def run(i):
        env = {"__name__":"__main__"}
        src = blocks[0]+"\n"+blocks[i]
        with redirect_stdout(io.StringIO()):
            exec(compile(src, f"part-{part:02}/lab-{i:02}", "exec"),env)
        plt.close("all")
        return env

    for i in range(1,len(blocks)):
        run(i)
    print(f"part-{part:02}  {len(blocks)-1} 个实验独立执行通过",flush=True)
    extra(part,run)
    print(f"part-{part:02}  追加反例通过",flush=True)


def check_index():
    """只用标准库检查离线阅读路径，不运行讲义或实验代码。"""
    def read(path):
        return (ROOT / path).read_text(encoding="utf-8-sig")

    def check_reader_page(page, text):
        # 离线检查分章链接与公式边界，详细排版另用数学渲染器检查。
        prose = re.sub(r"^```.*?^```", "", text, flags=re.S | re.M)
        assert "$" not in prose.splitlines(), page
        assert prose.splitlines().count("$$") % 2 == 0, page
        for href in re.findall(r"\]\(([^)]+)\)", prose):
            if href.startswith("https://"):
                continue
            path, _, anchor = href.partition("#")
            dest = (page.parent / path).resolve() if path else page
            assert dest.is_relative_to(ROOT) and dest.is_file(), (page, href)
            if anchor:
                assert f'<a name="{anchor}"></a>' in read(dest), (page, href)

    home, route, practice = map(read, ("README.md", "STUDY.md", "PRACTICE.md"))
    start = read("START.md")
    check_reader_page(ROOT / "START.md", start)
    assert "](START.md)" in home and "](START.md)" in route
    assert "](part-01/lessons/01.md)" in start
    assert all(f'<a name="{key}"></a>' in start for key in ("notation", "run", "slope"))
    pages = []
    for part, count in enumerate(COUNTS, 1):
        folder = Path(f"part-{part:02}")
        doc = read(folder / "README.md")
        assert f"](STUDY.md#part{part})" in home and f'<a name="part{part}"></a>' in route
        for name in ("data/README.md", "requirements.txt", "exercises.ipynb"):
            assert (ROOT / folder / name).is_file(), folder / name
        notebook = json.loads(read(folder / "exercises.ipynb"))
        text = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="markdown")
        for lab in range(1, count+1):
            key = f"lab{lab:02}"
            assert doc.count(f'<a name="{key}"></a>')==1 and f"](#{key})" in doc, (folder,key)
        found = sorted((ROOT / folder / "lessons").glob("*.md"))
        assert found, folder
        for page in found:
            n = len(pages)+1
            short = f"lessons/{n:02}.md"
            assert page == ROOT / folder / short, page
            target = f"]({folder.as_posix()}/{short})"
            assert all(target in s for s in (home,route,practice)), page
            assert doc.count(f"]({short})")>=2 and text.count(f"]({short})")>=2, page
            assert doc.count(f'<a name="ch{n:02}"></a>')==1, page
            assert practice.count(f'<a name="q{n:02}"></a>')==1, page
            body = read(page)
            check_reader_page(page, body)
            assert f"](../README.md#ch{n:02})" in body, page
            assert f"](../../PRACTICE.md#q{n:02})" in body, page
            image = f"images/guide-{n:02}.svg"
            assert body.count(f"](../{image})") == 1, page
            assert body.count('<a name="figure"></a>') == 1, page
            assert f"]({folder.as_posix()}/{short}#figure)" in route, page
            svg = ET.parse(ROOT / folder / image).getroot()
            ns = "{http://www.w3.org/2000/svg}"
            assert svg.tag == ns + "svg" and "viewBox" in svg.attrib, image
            assert all((svg.findtext(ns + name) or "").strip() for name in ("title", "desc")), image
            pages.append((page,body))
    assert len(pages)==27
    for (a,source),(b,target) in zip(pages,pages[1:]):
        for doc,here,there in [(source,a,b),(target,b,a)]:
            rel = Path(os.path.relpath(there,here.parent)).as_posix()
            assert f"]({rel})" in doc, (here,there)
    print(f"{len(COUNTS)} 篇、{len(pages)} 章、{sum(COUNTS)} 个实验的目录、图解与连续阅读路径通过")


def check_start():
    """执行入门程序，并复算更正成绩和所有成绩均无效两道变式。"""
    page = (ROOT / "START.md").read_text(encoding="utf-8-sig")
    code, = re.findall(r"^```python\n(.*?)^```", page, re.S | re.M)
    for scores, expected, line in [
        (None, [90, 60, 0, 80], "有效成绩及格率 0.75"),
        ([90, 60, None, 0, 100, 80], [90, 60, 0, 100, 80], "有效成绩及格率 0.8"),
        ([None, 120], [], "没有有效成绩"),
    ]:
        src = code if scores is None else re.sub(r"^scores = .+", f"scores = {scores}", code, count=1)
        scope = {}
        with redirect_stdout(io.StringIO()) as output:
            exec(compile(src, "START.md", "exec"), scope)
        assert scope["valid"] == expected and output.getvalue().splitlines()[-1] == line
    print("入门代码与两道变式通过", flush=True)


def check_lesson(chapter, verbose):
    if chapter == 1:
        check_start()
    matches = list(ROOT.glob(f"part-*/lessons/{chapter:02}.md"))
    assert len(matches) == 1, f"缺少或重复的讲义 {chapter}"
    doc = matches[0].read_text(encoding="utf-8-sig")
    blocks = re.findall(r"^```python\n(.*?)^```", doc, re.S | re.M)
    assert len(blocks) == (2 if chapter in {2, 3, 6, 10, 16} else 1)
    for i, code in enumerate(blocks, 1):
        scope = {"__name__": "__main__"}
        with redirect_stdout(io.StringIO()) as output:
            exec(compile(code, f"lesson-{chapter:02}/block-{i}", "exec"), scope)
        if verbose:
            print(output.getvalue(), end="")
        check_result(chapter, i, scope)
        if chapter == 10 and i == 1:
            check_paths(code)
    print(f"讲义 {chapter:02}  {len(blocks)} 段代码及复算通过", flush=True)


def check_paths(code):
    """替换 CRF 的正确路径，逐条对照手算权重和两个位置的梯度。"""
    import math
    import numpy as np

    for path, weight in [((0,0),1), ((0,1),3), ((1,0),2), ((1,1),3)]:
        case = re.sub(r"^gold = .*", f"gold = {path}", code, count=1, flags=re.M)
        scope = {}
        with redirect_stdout(io.StringIO()):
            exec(compile(case, f"CRF-{path}", "exec"), scope)
        assert scope["gold"] == path
        assert math.isclose(scope["loss"].item(), math.log(9/weight))
        marginals = np.array([[4,5],[3,6]])/9
        np.testing.assert_allclose(scope["e"].grad.numpy(), marginals-np.eye(2)[list(path)])


def check_result(chapter, i, g):
    """从讲义以外的等式、边界输入或项目事实做第二次核对。"""
    import numpy as np
    if chapter == 1:
        assert (len(g["base"]), len(g["expanded"]), len(g["clear"])) == (204,212,196)
        ids = {6,90,97,192}
        assert set(g["hold"].ID) == ids and ids.isdisjoint(g["clear"].ID)
        raw = g["raw"]
        repeat = g["audit"](raw.iloc[::-1])
        assert set(repeat[3].ID) == ids
        expect_value_error(g["audit"], raw.assign(ID=np.nan))
    elif chapter == 2 and i == 1:
        Z, beta = g["Z"], g["beta"]
        residual = g["y"][g["tr"]] - g["base"] - Z @ beta
        np.testing.assert_allclose(Z.T @ residual, g["alpha"] * beta, atol=1e-8)
        assert abs(residual.mean()) < 1e-10
        assert abs(np.abs(g["y"][g["te"]]-g["pred"]).mean() - .549348) < 1e-6
    elif chapter == 2:
        km, groups = g["km"], g["groups"]
        np.testing.assert_array_equal(km[:,None]==km, groups[:,None]==groups)
        assert sorted(np.bincount(groups)) == [9,15,16]
        assert np.isclose(g["tree"][:,2] @ g["tree"][:,2]/2, (g["x"]**2).sum())
    elif chapter == 3 and i == 1:
        assert g["counts"] == [40,40,40,38,39]
        names = g["table"].loc[g["pred"]!=g["y"],"学生ID"].tolist()
        assert names == ["S021"]
    elif chapter == 3:
        gain = g["expected_gain"]
        np.testing.assert_allclose(gain([0,2],0,1),[0,1])
        assert np.isclose(gain(1.,1.,1.),1/np.sqrt(2*np.pi))
        assert g["ei"].argmax() == 1
        expect_value_error(gain,0,-1,1)
        expect_value_error(gain,0,np.nan,1)
    elif chapter == 4:
        assert g["te"].tolist() == [2,8]
        assert g["word"][0].tolist() == [0,0]
        assert g["char"][0].tolist() == [23,0]
        np.testing.assert_allclose(g["word"][1], [5/8,5/8])
        np.testing.assert_allclose(g["char"][1], [.562169,5/8], atol=1e-6)
    elif chapter == 5:
        assert g["retained"] == [["我","和"],["苹果","香蕉","很"]]
        assert g["pool"]([]) == (None,[])
        assert g["retrieve"]([]) is None
        np.testing.assert_allclose(g["pool"](["狗","猫"])[0], g["pool"](["猫","狗"])[0])
        assert len(g["dbow"].dv) == 11
    elif chapter == 6 and i == 1:
        # 把整批拆开，平均两个单样本的梯度，另外验证补齐位没有贡献。
        pieces = [g["gradients"](x[x!=0][None,:],t[None]) for x,t in zip(g["ids"],g["y"])]
        for full,a,b in zip(g["normal"],*pieces):
            g["torch"].testing.assert_close(full,(a+b)/2)
        assert abs(g["analytic"].item()) > 1e-5
    elif chapter == 6:
        np.testing.assert_allclose(g["p"].detach().numpy(),[.99,-1.01],atol=1e-8)
        assert np.isclose(g["clipped"].norm().item(), 1.)
    elif chapter == 7:
        assert [(g["rows"][j] == 1).sum().item() for j in g["te"]] == [3, 2]
        assert set(g["vocab"].values()) == set(range(2,len(g["vocab"])+2))
    elif chapter == 8:
        assert g["a"].shape == (2,2,3,5)
        assert g["grad"].sum(-1).abs().max() < 1e-10
        assert not g["a"][1,:,:,3:].any()
        blocked = g["pad"].clone()
        blocked[0] = True
        expect_value_error(g["validate_keys"], blocked)
    elif chapter == 9:
        assert g["trained"].logits.shape == (4,2)
        assert g["tok"].unk_token_id in g["tok"]("未到")["input_ids"]
    elif chapter == 10 and i == 1:
        np.testing.assert_allclose(g["prob"].numpy(), np.array([1,3,2,3])/9)
        np.testing.assert_allclose(g["e"].grad.numpy(), [[-5/9,5/9],[1/3,-1/3]])
    elif chapter == 10:
        assert g["final"].shape == (4,10)
        assert g["final"].argmax(1).tolist() == [0,0,1,8]
        np.testing.assert_allclose(g["index"].norm(dim=1).numpy(),1,atol=1e-6)
        expect_value_error(g["encode"], ["好", " "])
        expect_value_error(g["encode"], [])
    elif chapter == 11:
        assert g["labels"].tolist() == [[-100,-100,-100,4,5,6],[-100,-100,-100,7,6,-100]]
        expect_value_error(g["make_labels"], g["ids"], g["mask"], 5)
        assert (g["labels"][:, 1:] != -100).sum(1).tolist() == [3, 2]
    elif chapter == 12:
        for key in ("lora_A", "lora_B"):
            values = [x for k,x in g["norms"].items() if key in k]
            assert len(values) == 2 and all(np.isfinite(values))
            assert (sum(values) > 0) == (key == "lora_B")
        assert sum(g["counts"].values()) == 179
        assert all("lora_" not in k for k,_ in g["merged"].named_parameters())
    elif chapter == 13:
        np.testing.assert_allclose(g["policy"].grad[3].numpy(), [0,0,0,0,-.25,.25,0])
    elif chapter == 14:
        assert g["paired"].sum().to_dict() == {"few":3,"role":3,"step":4,"zero":1}
    elif chapter == 15:
        status, hits = g["evidence"]([g["page"]],"R-17")
        left, right = hits[0][2]
        assert (left, right) == (3,21)
        assert status == "七" and g["page"]["text"][left:right] == hits[0][3]
        assert g["evidence"](g["docs"],"R-1")[0] == "缺证据"
    elif chapter == 16:
        if i == 1:
            assert g["lex"][:2] == ["r2","r1"] and g["topic"][:2] == ["r1","r2"]
            assert np.isclose(g["votes"]["r1"],23/132) and g["votes"]["r1"] == g["votes"]["r2"]
            assert g["df"]["R-71"] == 1 and g["mixed"][0] == "r1"
            assert g["bm25"]("R-99",g["bags"]["r1"]) == 0
        else:
            assert {r["doc"] for r in g["facts"]} == {"A24","A25"}
    elif chapter == 17:
        db = g["sqlite3"].connect(":memory:")
        try:
            db.executescript("""
            CREATE TABLE orders(id,owner,slot,version);
            CREATE TABLE receipts(owner,req,oid,ver,slot,result,PRIMARY KEY(owner,req));
            INSERT INTO orders VALUES ('o1','u1','18:00',4);
            """)
            g["db"] = db
            assert g["change"]("u1","  ","o1",4,"19:00",True) == "缺少标识"
            assert g["change"]("u1","a","o1",True,"19:00",True) == "请重新核实"
            assert db.execute("SELECT count(*) FROM receipts").fetchone() == (0,)
            assert g["change"](*g["args"][:-1], False) == "需确认"
            assert db.execute("SELECT version FROM orders").fetchone() == (4,)
            assert g["change"](*g["args"]) == 5
            assert g["change"](*g["args"]) == 5
            assert db.execute("SELECT version FROM orders").fetchone() == (5,)
        finally:
            db.close()
    elif chapter == 18:
        np.testing.assert_allclose(g["actual"].sum().item(),0,atol=1e-6)
        assert g["pair_loss"](g["s2"]) < g["pair_loss"](g["s"])
    elif chapter == 19:
        assert g["report"]["increase_pct"] == "87.49"
        assert g["report"]["sources"][1]["H"]["sheet"] == "homes"
        expect_value_error(g["evidence"], "homes.xlsx","info")
        for raw in ("", "N/A", float("nan"), "Infinity", None):
            expect_value_error(g["number"], raw)
        assert g["compare"](g["c"], g["w"])["status"] == "可复算"
        other = {**g["w"], "A": {**g["w"]["A"], "age":"14"}}
        assert g["compare"](g["c"], other)["status"] == "来源冲突"
    elif chapter == 20:
        apply = g["apply"]
        old = apply("丙","meal",{"city":"北京","time":"今晚"})[1]
        for patch in ({"time":" "}, {"city":123}, {"extra":"x"}, ["北京"]):
            assert apply("丙","correct",patch) == "请澄清"
            assert g["sessions"]["丙"].pending == old
        for confirm in (True, 1.0, "1", None):
            assert apply("丙","confirm",confirm=confirm) == "确认失效"
        apply("丙","cancel")
        assert apply("丙","confirm",confirm=old) == "确认失效"
        assert apply("丙","correct",{"time":"明晚"})=="请先说明任务"
    elif chapter == 21:
        ordered = [g["explain"](f"u{j}")[0][:2] for j in range(1,7)]
        assert ordered == [["C","E"], ["B","G"], ["A","E"], ["F"], ["A","C"], []]
        assert g["rank_by_user"] == dict(u1=1, u2=2, u3=2, u4=1, u5=1, u6=None)
        np.testing.assert_allclose(g["summary"].values,[5/6,5/6,4/6,(3+2/np.log2(3))/6])
    elif chapter == 22:
        fn = g["project"]
        expect_value_error(fn,g["x"],g["w"],-1,np.inf)
        expect_value_error(fn,g["x"]*np.nan,g["w"],-1,3)
        expect_value_error(fn,g["x"],g["w"],0,0)
        # 同为区间外的数，3.001 舍入后正好等于 255，30 需要实际裁剪。
        probe = np.array([[3.001],[30.]])
        pred, count = fn(probe,np.ones((1,1)),-1.,3.)
        raw = np.rint(probe/(4/255))+64
        assert count == 2 and raw[0,0] == 255 and raw[1,0] > 255
        np.testing.assert_allclose(pred, 191*4/255)
        assert fn(g["x"],g["w"],-1.,3.)[1] == 1
        assert fn(g["x"],g["w"],-1.,8.)[1] == 0
    elif chapter == 23:
        assert g["session"].get_inputs()[0].shape == ["batch",3,8,8]
        assert g["actual"].shape == (16,4,8,8)
    elif chapter == 24:
        assert g["calls"] == ["ok","blank","wrong","timeout"]
        assert [r.json().get("error") for r in g["replies"]] == [None,"bad_response","bad_response","timeout"]
    elif chapter == 25:
        a,b = g["a"],g["b"]
        np.testing.assert_allclose(b,9*a/(1+8*a))
        parts = [g[key] for key in ("tr","cal","te")]
        assert list(map(len,parts)) == [900,300,300]
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)),np.arange(len(g["y"])))
        assert ((a >= .5).sum(), (b >= .5).sum()) == (15,25)
        np.testing.assert_array_equal(b >= .5, a >= .1)
        truth = g["y"][g["cal"]]
        for scores, brier in [(a,.03201), (b,.03644)]:
            assert abs(np.mean((truth - scores)**2) - brier) < 5e-6
            assert abs(g["roc_auc_score"](truth,scores) - .95509) < 5e-6
    elif chapter == 26:
        assert g["train_targets"].tolist() == list(range(60,216))
        assert g["first_by_windows"] - g["first_by_rows"] == 12
        series = g["s"].pct.to_numpy()
        np.testing.assert_array_equal(g["X"], [series[i:i+60] for i in range(210)])
        np.testing.assert_array_equal(g["y"], series[60:])
    elif chapter == 27:
        a = g["summary"]
        valid = a[(a.train>=100)&(a.test>=10)]
        assert (len(valid), valid.dates.sum(), valid.valid_days.sum()) == (13,1548,1545)
        assert (a.pairs1-a.exact1).sum()==4553 and (a.pairs4-a.exact4).sum()==17496
        first = g["both"].iloc[0]
        assert (first.ts-first.row_time).total_seconds()==34*3600
        assert (first.site, str(first.ts)) == ("P","2024-11-24 16:00:00")
        assert str(first.source_time) == "2024-11-23 16:00:00"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请启用断言，不要使用优化模式")
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--index",action="store_true",help="检查全课目录和章节衔接，不运行示例")
    modes.add_argument("--lessons",action="store_true",help="改为检查各章讲义，数字使用章号")
    parser.add_argument("parts",nargs="*",type=int,help="默认篇号 1 至 8，讲义模式章号 1 至 27")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.index:
        if args.parts:
            parser.error("--index 检查全课，无需篇章号")
        check_index()
        raise SystemExit(0)
    if args.lessons:
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",USE_TF="0")
        for n in args.parts or range(1,28):
            if not 1<=n<=27:
                parser.error("独立讲义章号应在 1 至 27 之间")
            check_lesson(n,verbose=bool(args.parts))
        raise SystemExit(0)
    for n in args.parts or range(1,9):
        if not 1<=n<=8:
            parser.error("篇号应在 1 至 8 之间")
        check(n)
