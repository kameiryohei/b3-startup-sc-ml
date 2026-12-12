#!/usr/bin/env bash
# 提出された .ipynb を読み、演習を上から順に最後までできているかを確かめる（採点用）。
#
# 使い方：
#   1. 提出フォームに添付された .ipynb を、grading/submissions/ に入れる
#      （Google フォームの添付は、フォームを作った人のドライブの「（フォーム名）（File responses）」フォルダにある）
#   2. bash grading/grade.sh            … grading/submissions/ を見る
#      bash grading/grade.sh フォルダ   … 別のフォルダを見る
#
# ノートブックは実行し直さず、保存されている出力（実行した結果）だけを見る。
# 見ること：
#   - 各段階のセルが実行されているか、XXX が残っていないか、エラーが出ていないか
#   - 確かめるセルが ✅ OK になっているか
#   - 提出のまとめが、最後に実行されているか、確かめるセルと食い違っていないか
#     （食い違うときは、途中でやり直したあと、上から順に実行し直していない）
# 発展は任意なので、やっていなくても「できていない」には数えない。
# python3（標準ライブラリだけ）を使う。

set -euo pipefail

DIR="${1:-$(cd "$(dirname "$0")" && pwd)/submissions}"
if [ ! -d "$DIR" ]; then
  echo "フォルダがありません：$DIR" >&2
  exit 1
fi

python3 - "$DIR" <<'PY'
import json
import re
import unicodedata
import sys
from collections import defaultdict
from pathlib import Path

folder = Path(sys.argv[1])
files = sorted(p for p in folder.glob("*.ipynb") if not p.name.startswith("."))
if not files:
    print(f"{folder} に .ipynb がありません")
    sys.exit(0)

BLANK = re.compile(r"(=\s*XXX\b|\(\s*XXX\b|,\s*XXX\b)")


def text_of(cell):
    """セルの出力のうち、文字の部分をつなげて返す"""
    out = []
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream":
            out.append("".join(o.get("text", "")))
        elif o.get("output_type") in ("execute_result", "display_data"):
            out.append("".join(o.get("data", {}).get("text/plain", "")))
    return "\n".join(out)


def has_image(cell):
    return any("image/png" in o.get("data", {}) for o in cell.get("outputs", []))


def error_of(cell):
    for o in cell.get("outputs", []):
        if o.get("output_type") == "error":
            value = o.get("evalue", "").splitlines()[0] if o.get("evalue") else ""
            return f"{o.get('ename', 'Error')}：{value[:60]}"
    return None


def blank_left(cell):
    """XXX のまま書き換えていない行があるか（テンプレートの「return XXX」は除く）"""
    for line in cell["source"].splitlines():
        code = line.split("#")[0]
        if "return XXX" in code:
            continue
        if BLANK.search(code):
            return True
    return False


def find(cells, *needles, exclude=("DATA_URL",)):
    for i, c in enumerate(cells):
        if c["cell_type"] == "code" and all(n in c["source"] for n in needles) \
                and not any(e in c["source"] for e in exclude):
            return i
    return None


def grade(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    for c in cells:
        if isinstance(c.get("source"), list):
            c["source"] = "".join(c["source"])

    results = []   # (ok, 段階, 説明)

    def step(label, hole, check, check_ok, need_image=False):
        """hole：穴のあるセル、check：確かめるセル（なければ None）"""
        if hole is None:
            results.append((False, label, "セルが見つかりません（セルを消していないか）"))
            return False
        h = cells[hole]
        if h.get("execution_count") is None:
            results.append((False, label, "実行されていません"))
            return False
        if blank_left(h):
            results.append((False, label, "XXX が残っています"))
            return False
        err = error_of(h)
        if err:
            results.append((False, label, f"エラーが出ています（{err}）"))
            return False
        if need_image and not has_image(h):
            results.append((False, label, "図が出ていません"))
            return False
        if check is not None:
            c = cells[check]
            t = text_of(c)
            if c.get("execution_count") is None or not t:
                results.append((False, label, "確かめるセルが実行されていません"))
                return False
            if check_ok not in t:
                msg = next((l.split("：", 1)[-1] for l in t.splitlines() if "まだ" in l), "OK になっていません")
                results.append((False, label, f"確かめるセルが ❌ のままです（{msg.strip()[:60]}）"))
                return False
        results.append((True, label, ""))
        return True

    # 準備
    setup = find(cells, "DATA_URL", exclude=())
    if setup is None or "✅ OK" not in text_of(cells[setup]):
        results.append((False, "準備", "準備のセルが ✅ OK になっていません"))
    else:
        results.append((True, "準備", ""))

    step("3.1 データの読み込み", find(cells, "acc_test =", "gyro_test ="),
         find(cells, "確かめるセル", "acc_test.shape"), "✅ OK")
    step("3.2 波形を見る", find(cells, "activity =", "np.where(y_train == activity)"), None, "", need_image=True)
    step("3.3 特徴の表", find(cells, "def make_features(acc)"),
         find(cells, "確かめるセル", "np.shape(F_train)"), "✅ OK")
    ok34 = step("3.4 学習と正解率", find(cells, "model.fit(", "accuracy_score(y_test, pred)"),
                find(cells, "確かめるセル", '"accuracy" not in globals()'), "✅ OK")
    step("3.5 混同行列", find(cells, "show_results(y_test, pred)", exclude=("pred2", "DATA_URL")), None, "", need_image=True)

    # 3.4 の正解率（2 個の特徴なら、だいたい 66.5〜66.6% になる）
    acc34 = None
    i34 = find(cells, "model.fit(", "accuracy_score(y_test, pred)")
    if i34 is not None:
        m = re.search(r"正解率：([\d.]+)%", text_of(cells[i34]))
        acc34 = float(m.group(1)) if m else None

    # 4 発展（任意）
    adv = "やっていない"
    iv2 = find(cells, "def make_features_v2", "model2.fit")
    if iv2 is not None and cells[iv2].get("execution_count") is not None:
        err = error_of(cells[iv2])
        m = re.search(r"特徴の数：(\d+)　正解率：([\d.]+)%", text_of(cells[iv2]))
        if err:
            adv = f"エラー（{err}）"
        elif m and m.group(1) == "2":
            adv = "実行しただけ（特徴を足していない）"
        elif m:
            adv = f"{m.group(2)}%（特徴 {m.group(1)} 個）"

    # 5 提出のまとめ
    notes = []   # 確かめておきたいこと（できていないには数えない）
    name, host = "", ""
    isum = find(cells, "提出用のまとめ", "NAME =")
    summary = text_of(cells[isum]) if isum is not None else ""
    if isum is None:
        results.append((False, "5 提出", "提出のセルが見つかりません"))
    elif cells[isum].get("execution_count") is None or "提出用のまとめ" not in summary:
        err = error_of(cells[isum])
        results.append((False, "5 提出", f"まとめのセルが実行されていません{('（' + err + '）') if err else ''}"))
    else:
        row = next((l[len("集計用："):] for l in summary.splitlines() if l.startswith("集計用：")), "")
        parts = row.split(",") + [""] * 6
        name, host = parts[0].strip(), parts[4].strip()
        problems = []
        if not name:
            problems.append("名前（NAME）が書き換えられていません")
        # まとめが一番最後に実行されたか
        counts = [c.get("execution_count") or 0 for c in cells if c["cell_type"] == "code"]
        if (cells[isum].get("execution_count") or 0) < max(counts):
            notes.append("まとめのセルのあとに、別のセルを実行しています（まとめが最新でないかもしれません）")
        # 確かめるセルとまとめが食い違っていないか（同じ流れで実行し直していないと食い違う）
        mismatch = []
        for label, key in (("3.1", "3.1 読み込み"), ("3.3", "3.3 特徴の表"), ("3.4", "3.4 学習と予測")):
            line = next((l for l in summary.splitlines() if l.startswith(key)), "")
            checked = next((ok for ok, lab, _ in results if lab.startswith(label)), False)
            if checked and "❌" in line:
                mismatch.append(label)
        if mismatch:
            problems.append(f"まとめでは {'・'.join(mismatch)} が ❌ です。確かめるセルは OK なので、"
                            "途中でやり直したり再起動したりしたあと、上から順に実行し直していません")
        if problems:
            results.append((False, "5 提出", "／".join(problems)))
        else:
            results.append((True, "5 提出", ""))

    if ok34 and acc34 is not None and not (65.5 <= acc34 <= 67.5):
        notes.append(f"3.4 の正解率が {acc34:.1f}% です（ふつうは 66.5% くらい。特徴の作り方が違うかもしれません）")

    return {
        "file": path.name, "name": name, "host": host, "results": results,
        "acc34": acc34, "adv": adv, "notes": notes,
    }


def pad(text, width):
    """全角を 2 文字ぶんとして、width にそろえる（長ければ切る）"""
    out, w = "", 0
    for ch in text:
        cw = 2 if unicodedata.east_asian_width(ch) in "WF" else 1
        if w + cw > width:
            break
        out, w = out + ch, w + cw
    return out + " " * (width - w)


graded = []
for p in files:
    try:
        graded.append(grade(p))
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError) as e:
        graded.append({"file": p.name, "name": "", "host": "", "results": [(False, "ファイル", f"ノートブックとして読めません（{e.__class__.__name__}）")],
                       "acc34": None, "adv": "", "notes": []})

for g in graded:
    ng = [r for r in g["results"] if not r[0]]
    print(f"==== {g['file']}（名前：{g['name'] or '不明'}）")
    for ok, label, msg in g["results"]:
        print(f"  {'✅' if ok else '❌'} {label}{'：' + msg if msg else ''}")
    print(f"  ・ 4 発展（任意）：{g['adv'] or '-'}")
    for n in g["notes"]:
        print(f"  ⚠ {n}")
    if ng:
        print(f"  → できていないところが {len(ng)} つあります：{'、'.join(r[1] for r in ng)}")
    else:
        print("  → 最後まで、すべてできています")
    print()

# 一覧
print("==== 一覧")
print(f"  {pad('名前', 18) + '  '}{pad('結果', 20)}{'3.4':>6}  発展（任意）")
for g in graded:
    ng = sum(1 for r in g["results"] if not r[0])
    result = "すべてできた" if ng == 0 else f"できていない {ng} つ"
    acc = f"{g['acc34']:.1f}%" if g["acc34"] is not None else "-"
    print(f"  {pad(g['name'] or g['file'], 18) + '  '}{pad(result, 20)}{acc:>6}  {g['adv'] or '-'}")
done = sum(1 for g in graded if all(r[0] for r in g["results"]))
print(f"\n  {len(graded)} 人のうち、すべてできた人は {done} 人")

# 同じ環境（同じ画面）から出された提出
by_host = defaultdict(list)
for g in graded:
    if g["host"]:
        by_host[g["host"]].append(g["name"] or g["file"])
dup = {h: n for h, n in by_host.items() if len(n) > 1}
if dup:
    print("\n⚠ 同じ環境（同じ Colab）で実行された提出があります。他の人の画面で名前だけ変えていないか確かめてください：")
    for h, n in dup.items():
        print(f"  {h}：{'、'.join(n)}")
PY
