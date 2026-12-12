# B3 スタートアップ SC 班：センシングデータを用いた機械学習ワーク

[![Colab で開く](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kameiryohei/b3-startup-sc-ml/blob/main/har_handson.ipynb)

スマートフォンの加速度センサーの値から、人の行動（歩く・座る・寝るなど）を当てる演習です。
上のボタンから Google Colab でノートブックを開き、上から順に実行してください。
最初のセルがデータ（`har_small.npz`）を自動でダウンロードします。

開いたら、まず画面上の「ドライブにコピー」ボタンを押して自分の Google ドライブにコピーし、開いたコピーの方で進めてください。コピーしないと、書き換えた内容が保存されません。

## ファイル

| ファイル | 中身 |
|---|---|
| `har_handson.ipynb` | 演習のノートブック（`XXX` のところを書き換える） |
| `har_small.npz` | 演習で使う分だけを取り出したデータ |

## データの出典とライセンス

`har_small.npz` は、次のデータセットから、加速度（total_acc）と角速度（body_gyro）の窓と、行動のラベル・被験者の番号を取り出して、1 つのファイルにまとめたものです。
値は float16 にしています。ラベルは 1〜6 を 0〜5 にずらしています。

- J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto, and X. Parra, "Human Activity Recognition Using Smartphones," UCI Machine Learning Repository, 2012. https://doi.org/10.24432/C54S4K
- D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, "A Public Domain Dataset for Human Activity Recognition Using Smartphones," Proc. ESANN 2013.

元のデータセットは [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) で公開されており、`har_small.npz` も同じく CC BY 4.0 です。
