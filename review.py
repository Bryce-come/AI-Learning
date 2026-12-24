"""运行仓库内的课程实验并对重要边界条件复测。使用方法见 REVIEW.md。"""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re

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

    if part == 3:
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
    if part >= 3:
        extra(part,run)
        print(f"part-{part:02}  追加反例通过",flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请启用断言，不要使用优化模式")
    parser = argparse.ArgumentParser()
    parser.add_argument("parts",nargs="*",type=int,help="篇号，默认运行 3 至 8")
    args = parser.parse_args()
    os.chdir(ROOT)
    for n in args.parts or range(3,9):
        if not 1<=n<=8:
            parser.error("篇号应在 1 至 8 之间")
        check(n)
