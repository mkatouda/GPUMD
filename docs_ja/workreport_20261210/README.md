# 作業報告書: NEP の BEC 偏差損失(DR-010)の実装とテスト検証

- 作業日: 2026-12-09(報告書作成 2026-12-10)
- 対象リポジトリ: mkatouda/GPUMD の `develop`(最終 `2b8122bf`)
- 要求元: GPUMD-polymer-apps の依頼書 `docs/gpumd-requests/2026-12-09_nep_bec_deviation_loss.md`
- 関連仕様: DR-010、ADR-0010、DES-0006
- 検証記録: VER-0043(段階 1)、VER-0044(段階 2)
- 実行環境: RTX A6000(sm_86)、CUDA 12.3

## 1. 目的

qNEP の学習で、Born 有効電荷(BEC)の「偏差」(元素ごとの平均を引いた成分)と、複製ペア間の差を直接合わせる損失項を追加する。BEC の絶対値は音響和則(ASR)のずれで汚れるため、ずれに依存しない量で学習したいという依頼に対応した。

![NEP の BEC 偏差損失の概念図](figures/fig_bec_dev_loss_concept.png)

*図 1: 問題(A)、2 つの損失項の考え方(B)、学習への組み込み(C)。BEC の値は概念を示す模式値で、実データではない。生成スクリプトは `scripts/make_infographic.py`。*

## 2. 実装した内容

| 段階 | キーワード | 内容 |
|---|---|---|
| 1 | `lambda_z_dev` | 構造ごと・元素ごとに BEC の平均を引き(予測と参照の両方)、その残差の RMSE を損失に加える。原子が 1 個の元素は 0 を寄与する。 |
| 2 | `lambda_dz` | ペア差 ΔZ = [Z~(+) − Z~(−)]/2(Z~ = Z − ΣZ/N)の RMSE を損失に加える。ペアは、コメント行の `bec_pair=<id>` と `bec_pair_sign=+\|-` で指定する。 |

主な仕様上の決定は、次のとおり(段階 2 の決定は 2026-12-09 に人が承認)。
- 新しい印 `bec_pair` と新クラス `BecDifference` を使い、既存の `energy_difference.cu` は変更しない。
- `lambda_d` と `lambda_dz` の併用は入力エラーにする。
- 相対誤差版は入れない。
- ペア id は一意にする(複製したペアには別の id を付ける)。
- `loss.out` の列は、該当キーワードが有効なときだけ追加する(`rmse_z_dev_*`、続いて `rmse_dz_*`)。キーワードがなければ、`loss.out` と `nep.txt` は従来とバイト単位で同一になる。
- `nep.txt` の形式は変更なし。`bec_rev0` と `bec_rev1` でそのまま読める(実測済み)。逆変換スクリプトは不要。

## 3. 変更ファイル(`e5deccb0` → `2b8122bf`)

26 ファイル、+1793 / −22 行。
- 新規: `src/main_nep/common/bec_difference.{cu,cuh}`、`tests_pytest/test_nep_bec_loss_terms.py`、`tests_pytest/test_nep_bec_pair_loss.py`、`doc/nep/input_parameters/lambda_z_dev.rst`、`lambda_dz.rst`
- 変更: `nep_charge_dataset`、`nep_charge_parameters`、`nep_charge_reader`、`nep_energy_reader`(条件 1 行)、`nep_output`、`nep_training`、`nep_charge`、`nep_charge_vdw`、`loss_out.rst` ほかのマニュアル
- 仕様: DR-010、ADR-0010、DES-0006、`specs/traceability.yaml`、VER-0043、VER-0044

コミットとマージ: 段階 1 は `34695ff9`(マージ `0d07d93a`)、段階 2 は `98051482`(マージ `2b8122bf`)。いずれも origin に push 済み。

## 4. 進め方

1. 依頼書を確認し、実装計画を作成した。人が段階 0(仕様の起草)とキーワード名、偏差・ASR の扱いを承認した。
2. DR-010、ADR-0010、DES-0006 を起草し、人が承認した。
3. 実装は `gpumd-implementer` に委任し、親が差分を確認した。
4. 独立レビュー(`numerical-gpu-reviewer`、`api-compat-reviewer`)と `--suite full` を行い、問題がなければコミットした。
5. `develop` へマージして push した。

## 5. テストと検証の結果

すべて検証(verification)と回帰(regression)であり、実データによる妥当性確認(validation)ではない。回帰用のビルドは、基準側・候補側とも `-DDEBUG` で同じフラグにそろえた。

### 5.1 段階 1(`lambda_z_dev`、VER-0043)

| 項目 | 結果 |
|---|---|
| キーワードなしでのバイト同一性(`loss.out`、`nep.txt`。100 世代、個体数 20、seed 5、合成 BEC データ。qnep1、qnep2、charge_vdw 1、qnep2 + `charge_transfer 3.0`) | 4 モデルとも同一 |
| 損失列と、独立な float64 の numpy 参照値との比較 | rel 1e-5 + abs 1e-5 以内(5 桁出力の許容)。測定した範囲では相対 1e-6 程度 |
| `test_nep_bec_loss_terms.py` | 21 件通過(拒否 7 件を含む: 値なし、値 2 個、負、文字、nan、BEC ラベルなし、他モデル) |
| `--suite full` | 256 通過、1 失敗、relations 25/25 |
| `compute-sanitizer --tool racecheck` | 危険 0 件 |

失敗の 1 件は `qnep_pppm_future_bec` で、`bec.xyz` の 13 番目の値が絶対差 1.17e-5(許容 1e-5)だった。qNEP の PPPM の float 誤差で、VER-0038 に記録済みのもの。`gpumd` のソースは変更していない。

### 5.2 段階 2(`lambda_dz`、VER-0044)

| 項目 | 結果 |
|---|---|
| キーワードなしでのバイト同一性(同条件、4 モデル) | 同一 |
| `lambda_z_dev 1` のみ(段階 1 に変化がないこと) | 4 モデルとも同一 |
| `lambda_dz 0` と、キーワードなしの比較 | 同一 |
| 損失列と、独立な float64 の numpy 参照値との比較 | 相対 6e-7 〜 2.4e-6(4 モデル、学習・テスト) |
| `test_nep_bec_pair_loss.py` | 38 件通過(手計算値 1/6、ペアの向き、ASR のずれへの不変性、`batch 2`/`batch 4` での分割、拒否 20 件超、ペアにならない構造) |
| 関連テスト一式(`-m "not slow"`) | 120 件通過、0 失敗 |
| `racecheck`(charge_mode 2、`lambda_dz 40`、batch 4) | 危険 0 件 |
| `--suite full`(基準 = 段階 1 のビルド) | 257 通過、0 失敗、relations 25/25 |

### 5.3 独立レビュー

- 数値・GPU レビュー(段階 1): BLOCKER 1 件。`gpu_sum_bec_dev_error` で、カウントのループと平均のループの間に `__syncthreads()` がなく、共有メモリの競合があった。修正済み。MINOR(ヘッダーの桁、予測モードでの誤判定、nan の検証漏れ)も修正した。
- API レビュー(段階 1): BLOCKER・MAJOR なし。MINOR(宣言の整形、貢献者の記載)を修正した。
- 段階 2 の数値・GPU レビュー: BLOCKER・MAJOR なし。MINOR は、ペアのないバッチで `rmse_dz_train = 0` になること(ドキュメントに記載)など。
- 段階 2 の API レビュー: BLOCKER・MAJOR なし。MINOR(貢献者の記載、ドキュメントの文言)を修正した。

### 5.4 リリースビルドの確認

`bec_rev2`(`2b8122bf`、リリースビルド、sm_86、CUDA 12.3、`-DDEBUG` なし)で、関連の pytest が 59 件通過、2 件スキップだった。

## 6. 配布物

`/home/katouda/bin/GPUMD/bec_rev2/`(`gpumd`、`nep`、`tb`、`SHA256SUMS`、`README.md`)。`bec_rev0` と `bec_rev1` は変更していない。

| ファイル | SHA-256 |
|---|---|
| `gpumd` | `53b7becce440c22f9e47c8071f7393b5e1c4d039ea8ca04dcdb71c25bf883ac6` |
| `nep` | `33013c465f5c53e11b922214210d6f000545c4561cb189a11089ec59895f2a1a` |
| `tb` | `491cf17322f72de0d058be6452e06e044ca834d99be8553a10b142ad67af1f66` |

## 7. 依頼元との連絡

下書きは `/home/katouda/work/dielectric-response_pj/tmp/nep_reverse_converter_20261209/` にある(00 問い合わせ、01・02 返信、03 完了連絡)。途中で「旧版が新形式の `nep.txt` を読めない」という私の前提が誤りと分かった。依頼元の回答と実測(`bec_rev0` が `develop` 出力の `nep.txt` を同一の予測で読むこと)で確認し、逆変換スクリプトの計画は取り下げた。ペア数の記述(7 組、28 構造)も、依頼元の指摘で訂正した。

## 8. 未検証・制限

- 依頼元の実データ(R6-3 ctrl s1、`bec_rev0`)での AC-1 は未確認。
- 複数 GPU でペアが分割されないこと(AC-5)は未確認(GPU は 1 枚)。
- HIP は未ビルド。
- clang-format 19 は未実行(ローカルは 16.0.3 のため、手で整形)。
- `nep.restart` の、ビルド間の互換性は未確認。
- `total` に `lambda_dz` の項が含まれることを、テストで直接確認していない。
- ペアを含まないバッチや、3 バッチ以上に未ペア構造とペアが混在する場合は、テストしていない。
- DR-010 のトレーサビリティは `partial`(実装済みとは報告しない)。

## 9. 後始末の保留事項

- 古い worktree `agent-a96a735e…` とそのブランチの削除は、権限で拒否されたまま。
- `dr010-wt`、`dr010-s2-wt` ほかの worktree、作業ブランチ、基準側のバイナリは、指示があるまで残している。
- 未追跡の `docs_ja/dftd/docx/` を、コミットするかどうかは未決定。

## 10. 次の作業の候補

1. 依頼元の実データで AC-1 を確認してもらう(`bec_rev2` を使用)。
2. 完了連絡(下書き 03)を依頼元に送る。
3. 複数 GPU と `nep.restart` の確認、必要に応じて HIP のビルド。
4. 上記の後始末。
