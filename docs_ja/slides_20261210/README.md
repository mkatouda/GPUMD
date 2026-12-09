# 共同研究者向け作業報告スライド（pptx）: NEP の BEC 偏差損失（DR-010）

- `GPUMD_dr010_bec_dev_loss_report.pptx`: 15 枚。想定読者は材料シミュレーションの専門家（共同研究者）。テンプレートは `docs_ja/slides/GPUMD_dftd_qnep_report.pptx` と同じ RIST-template.pptx（このリポジトリには含めない）で、レイアウト関数は `docs_ja/slides/scripts/build_slides.py` に準拠。
- 内容は `docs_ja/workreport_20261210/README.md` と `specs/verification/VER-0043`、`VER-0044` の転記で、新たな測定値はない。各スライドの発表者ノートに出典を入れた。図の BEC 値は概念を示す模式値（実データではない）。

## 構成
1 表題 / 2 要旨 / 3 背景と目的 / 4 問題 / 5 手法の全体像 / 6 段階 1 / 7 段階 2 / 8 入力・出力・制約 / 9 実装 / 10 検証 1 / 11 検証 2 / 12 独立レビュー / 13 配布物と連絡 / 14 限界・未了 / 15 まとめと今後

## 再生成
```
cd docs_ja/slides_20261210
/home/katouda/miniforge3/envs/py312-gpumd/bin/python scripts/make_figures.py figures
RIST_TEMPLATE=/home/katouda/data/RIST-template.pptx \
  /home/katouda/miniforge3/envs/py312-pptx/bin/python scripts/build_slides.py figures GPUMD_dr010_bec_dev_loss_report.pptx
```

## 未確認
- この環境では LibreOffice が動かず、PowerPoint での表示（文字のあふれ、表の折り返し）を確認していない。文字量は見積り（ビルド時の警告 0 件）で抑えている。図は画像として目視確認した。
