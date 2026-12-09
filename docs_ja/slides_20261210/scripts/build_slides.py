"""Build the DR-010 work-report deck (docs_ja/workreport_20261210) from /home/katouda/data/RIST-template.pptx.
Layout helpers follow docs_ja/slides/scripts/build_slides.py. All numbers are transcribed from docs_ja/workreport_20261210/README.md and
specs/verification/VER-0043, VER-0044; nothing is newly measured.
Usage: [RIST_TEMPLATE=/path/RIST-template.pptx] python build_slides.py <figures_dir> <out.pptx>"""
import copy
import os
import math
import sys
import unicodedata
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt

FIG = sys.argv[1]
OUTFILE = sys.argv[2]
prs = Presentation(os.environ.get('RIST_TEMPLATE', '/home/katouda/data/RIST-template.pptx'))
L_TITLE, L_BODY, L_TONLY = prs.slide_layouts[0], prs.slide_layouts[1], prs.slide_layouts[5]
warnings = []

# drop the two template slides
ids = prs.slides._sldIdLst
for sid in list(ids):
    prs.part.drop_rel(sid.rId)
    ids.remove(sid)


def width_chars(s):
    return sum(1.0 if unicodedata.east_asian_width(c) in 'WF' else 0.55 for c in s)


def est_height(paras, size, width_in):
    cpl = width_in * 72 / size
    lines = sum(max(1, math.ceil(width_chars(t) / cpl)) for t, _ in paras)
    return lines * size * 1.3 / 72 + len(paras) * size * 0.35 / 72


def add_slide_number(slide, layout):
    for sh in layout.placeholders:
        if sh.placeholder_format.idx == 12:
            slide.shapes._spTree.append(copy.deepcopy(sh._element))


def set_title(slide, text, no):
    t = slide.shapes.title
    t.text_frame.text = text
    n = width_chars(text)
    size = 24 if n <= 26 else 20 if n <= 32 else 18
    if n > 38:
        warnings.append(f'slide {no}: title long ({n:.0f})')
    for p in t.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(size)


def fill_body(ph, bullets, size, no, left=None, top=None, width=None, height=None):
    if left is not None:
        ph.left, ph.top, ph.width, ph.height = Inches(left), Inches(top), Inches(width), Inches(height)
    tf = ph.text_frame
    tf.word_wrap = True
    paras = []
    for i, b in enumerate(bullets):
        text, lvl = (b, 0) if isinstance(b, str) else b
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = lvl
        r = p.add_run()
        r.text = text
        r.font.size = Pt(size - 2 * lvl)
        paras.append((text, lvl))
    w = ph.width / 914400 - 0.6
    h = ph.height / 914400
    need = est_height(paras, size, w)
    if need > h:
        warnings.append(f'slide {no}: body may overflow (need {need:.2f} in > {h:.2f} in, {size} pt)')


def put_image(slide, name, x, y, w, h):
    im = Image.open(f'{FIG}/{name}')
    ar = im.width / im.height
    if w / h > ar:
        ph_, pw_ = h, h * ar
    else:
        pw_, ph_ = w, w / ar
    slide.shapes.add_picture(f'{FIG}/{name}', Inches(x + (w - pw_) / 2), Inches(y + (h - ph_) / 2),
                             Inches(pw_), Inches(ph_))


def add(no, title, bullets, images=(), notes='', size=None):
    slide = prs.slides.add_slide(L_BODY)
    set_title(slide, title, no)
    body = [s for s in slide.placeholders if s.placeholder_format.idx == 1][0]
    if images:
        fill_body(body, bullets, size or 14, no, 0.5, 4.9, 9.0, 1.95)
        n = len(images)
        gap = 0.1
        w = (9.0 - gap * (n - 1)) / n
        for i, im in enumerate(images):
            put_image(slide, im, 0.5 + i * (w + gap), 0.85, w, 3.95)
    else:
        fill_body(body, bullets, size or 20, no)
    add_slide_number(slide, L_BODY)
    slide.notes_slide.notes_text_frame.text = notes
    return slide



def textbox(slide, x, y, w, h, lines, size, bullet=True):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, t in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run()
        r.text = ('• ' + t) if bullet else t
        r.font.size = Pt(size)
        p.space_after = Pt(3)
    return tb


def table(slide, x, y, rows, colw, size, no):
    nr, nc = len(rows), len(rows[0])
    heights = []
    for r in rows:
        mx = 1
        for t, w in zip(r, colw):
            cpl = max(1.0, (w - 0.12) * 72 / size)
            mx = max(mx, math.ceil(width_chars(str(t)) / cpl))
        heights.append(mx * size * 1.25 / 72 + 0.09)
    total = sum(heights)
    shp = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(colw)), Inches(total))
    tbl = shp.table
    for i, w in enumerate(colw):
        tbl.columns[i].width = Inches(w)
    for ri, r in enumerate(rows):
        tbl.rows[ri].height = Inches(heights[ri])
        for ci, t in enumerate(r):
            c = tbl.cell(ri, ci)
            c.margin_left = c.margin_right = Inches(0.05)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.text_frame.word_wrap = True
            c.text_frame.text = str(t)
            for p in c.text_frame.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(size)
                    run.font.bold = (ri == 0)
    if y + total > 7.0:
        warnings.append(f'slide {no}: table may overflow (bottom {y + total:.2f} in)')
    return total


def add_table_slide(no, title, rows, colw, size, bullets=(), notes=''):
    slide = prs.slides.add_slide(L_TONLY)
    set_title(slide, title, no)
    h = table(slide, 0.5, 0.95, rows, colw, size, no)
    if bullets:
        y = 0.95 + h + 0.2
        textbox(slide, 0.5, y, 9.0, 6.9 - y, list(bullets), 14)
        need = est_height([(b, 0) for b in bullets], 14, 8.4)
        if y + need > 7.0:
            warnings.append(f'slide {no}: bullets may overflow (bottom {y + need:.2f} in)')
    add_slide_number(slide, L_TONLY)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def add_eq_slide(no, title, eq_img, bullets, notes='', eq_h=1.7, size=16):
    slide = prs.slides.add_slide(L_BODY)
    set_title(slide, title, no)
    body = [s for s in slide.placeholders if s.placeholder_format.idx == 1][0]
    put_image(slide, eq_img, 0.5, 0.95, 9.0, eq_h)
    fill_body(body, bullets, size, no, 0.5, 0.95 + eq_h + 0.15, 9.0, 6.9 - (0.95 + eq_h + 0.15))
    add_slide_number(slide, L_BODY)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


# ---- 1. title ----
s = prs.slides.add_slide(L_TITLE)
s.shapes.title.text_frame.text = 'NEP の Born 有効電荷（BEC）偏差損失の\n実装と検証'
for p in s.shapes.title.text_frame.paragraphs:
    for r in p.runs:
        r.font.size = Pt(30)
s.placeholders[1].text_frame.text = '2026.12.10'
s.notes_slide.notes_text_frame.text = ('対象: mkatouda/GPUMD develop（2b8122bf）。出典: docs_ja/workreport_20261210/README.md、'
                                       'specs/verification/VER-0043・VER-0044、specs/requirements/DR-010。数値はすべて記録からの転記で、新たな測定はない。')

add(2, '要旨', [
    '目的: qNEP の学習で、BEC の絶対値でなく「ずれに左右されない量」を直接合わせる損失項を追加',
    '段階 1  lambda_z_dev: 元素ごとの平均を引いた BEC（偏差）の誤差',
    '段階 2  lambda_dz: 複製ペア (+)/(−) の BEC 差の誤差',
    '検証: キーワードなしで結果が従来とバイト同一。独立な float64 参照と相対 1e-6 台で一致。全回帰 257 通過・0 失敗',
    '未確認: 依頼元の実データでの効果、複数 GPU、HIP',
], size=18, notes='docs_ja/workreport_20261210/README.md 1〜2 章、5 章、8 章。')

add(3, '背景と目的', [
    'BEC Z: 原子が動いたときの分極の変化（原子ごとの 3×3 テンソル）。誘電応答・赤外・AC 電場 MD の基礎量',
    '理想では全原子の和がゼロ（音響和則 ASR）。参照にも予測にも、一様なずれ δ が乗り、和がゼロにならない',
    '絶対値で合わせると、ずれまで学習してしまう。ずれに依存しない量で学習したい（依頼元 GPUMD-polymer-apps の依頼書）',
    '追加するのは損失項のみ。モデル構造・nep.txt の形式は変えない',
], size=18, notes='workreport 1 章。依頼書: GPUMD-polymer-apps/docs/gpumd-requests/2026-12-09_nep_bec_deviation_loss.md。')

add(4, '問題: 一様なずれが誤差を支配する', [
    '左: 参照と予測の生の BEC（模式図）。どちらも和が 0 でなく、ずれの大きさも別々',
    '右: 絶対値の誤差（灰）は、ずれのためほぼ一様に大きい。偏差の誤差（緑）はずっと小さい',
    '絶対値で学習すると、ずれを合わせることにネットワークの容量を使ってしまう',
], images=['D1_problem.png'], size=16,
    notes='模式値（実データではない）。図は docs_ja/workreport_20261210/figures の図の概念を再描画。数値は図用の固定値。')

add_eq_slide(5, '手法の全体像: 2 つの損失項', 'D4_loss.png', [
    '既存の L_z（絶対値）に、偏差の項 L_z_dev と、ペア差の項 L_dz を加える（既定 λ = 0 は無効）',
    '平均は予測と参照の両方から引く。誤差は構造ごとに原子数で割り、成分数 9 で平均して平方根',
    '段階 2 は ASR（全原子平均）を引いたうえでペアの差を取る。共通のずれは打ち消される',
], notes='DES-0006、ADR-0010。RMSE は get_rmse_bec と同じ規約（構造ごとに誤差/原子数、成分数 9、has_type の切り分け、平方根）。',
    eq_h=2.1, size=17)

add(6, '段階 1  lambda_z_dev: 元素ごとの偏差', [
    '構造ごと・元素ごとに BEC の平均を引き、残り（偏差）の RMSE を損失に加える',
    '左と中: 参照・予測の生の値と元素平均（破線）。右: 平均を引くと、ずれが消えて形だけが比べられる',
    '原子が 1 個しかない元素は 0 を寄与する（平均を引くと 0 になるため）',
], images=['D2_stage1.png'], size=16,
    notes='DR-010 R1、DES-0006。模式値。BEC ラベルがない学習では入力エラー（prediction 以外）。')

add(7, '段階 2  lambda_dz: 複製ペアの差', [
    '同じ構造の 2 つの状態 (+)/(−) を、コメント行の bec_pair=<id> と bec_pair_sign=+|- で対にする',
    '各構造から全原子平均を引いて（Z̃ = Z − ΣZ/N）、差 ΔZ = [Z̃(+) − Z̃(−)]/2 の RMSE を損失に加える',
    '左: 引いたあとの Z̃(+)/Z̃(−)。右: ペア差の予測と参照の比較',
], images=['D3_stage2.png'], size=16,
    notes='DR-010 R2。ペアは同一バッチに入れる（energy_difference.cu の方式を複製した新クラス BecDifference）。模式値。')

add_table_slide(8, '入力・出力・制約', [
    ['項目', '内容'],
    ['nep.in', 'lambda_z_dev <値>、lambda_dz <値>（既定 0 = 無効。負・nan・値なし・BEC ラベルなしは入力エラー）'],
    ['ペアの指定', 'コメント行: bec_pair=<id> と bec_pair_sign=+ または -。id は一意（複製したペアには別の id）'],
    ['loss.out', '有効なときだけ列を追加: Zd-Train/Test（段階 1）、続いて dZ-Train/Test（段階 2）'],
    ['併用', 'lambda_d（エネルギー差）と lambda_dz の併用は入力エラー。相対誤差版はない'],
    ['従来との関係', 'キーワードがなければ、loss.out と nep.txt は従来とバイト同一。nep.txt の形式は変更なし'],
], [1.7, 7.3], 14, notes='ADR-0010、doc/nep/input_parameters/lambda_z_dev.rst・lambda_dz.rst・loss_out.rst。')

add_table_slide(9, '実装', [
    ['項目', '内容'],
    ['変更規模', '26 ファイル、+1793 / −22 行（e5deccb0 → 2b8122bf）'],
    ['段階 1', 'GPU カーネル gpu_sum_bec_dev_error と get_rmse_bec_dev（nep_charge_dataset）。nep_charge と nep_charge_vdw の fitness に組み込み'],
    ['段階 2', '新クラス BecDifference（bec_difference.cu/.cuh）。ペアの解析・検証・グループ化、1 ペア 1 ブロックのカーネル、平均は倍精度'],
    ['既存コード', 'energy_difference.* は変更なし。nep_energy_reader.cu は条件 1 行のみ'],
    ['文書・試験', 'doc/ に 2 ページ追加。pytest 59 件（21 + 38）。仕様 DR-010、ADR-0010、DES-0006'],
], [1.7, 7.3], 14, notes='workreport 3 章。コミット: 段階 1 は 34695ff9（マージ 0d07d93a）、段階 2 は 98051482（マージ 2b8122bf）。')

add_table_slide(10, '検証 1: 同一性と参照値との一致', [
    ['検査', '結果'],
    ['キーワードなしでの loss.out と nep.txt（100 世代、個体数 20、seed 5、合成 BEC、qnep1 / qnep2 / charge_vdw / qnep2 + charge_transfer）', '段階 1・段階 2 とも 4 モデルでバイト同一'],
    ['lambda_z_dev のみ有効のときの、段階 2 の追加前後', '4 モデルとも同一'],
    ['損失列と、独立な float64 の numpy 参照値（5 桁出力が許容）', '段階 1: 相対 1e-6 程度。段階 2: 相対 6e-7〜2.4e-6'],
    ['手計算値と不変性（段階 2）', 'ペア差 1/6 の手計算値、ペアの向き、ASR のずれへの不変性、batch 分割で合格'],
], [5.0, 4.0], 13, notes='VER-0043、VER-0044。検証（verification）と回帰（regression）であり、DFT・実験との比較（validation）ではない。')

add_table_slide(11, '検証 2: テスト・回帰・競合検査', [
    ['検査', '結果'],
    ['pytest: test_nep_bec_loss_terms.py', '21 件通過（拒否 7 件を含む）'],
    ['pytest: test_nep_bec_pair_loss.py', '38 件通過（拒否 20 件超を含む）'],
    ['関連テスト一式（-m "not slow"）', '120 件通過、0 失敗'],
    ['回帰 --suite full（段階 1。基準は上流取り込み後のビルド）', '256 通過・1 失敗（qnep_pppm_future_bec、PPPM の float 誤差で既知）。relations 25/25'],
    ['回帰 --suite full（段階 2。基準は段階 1 のビルド）', '257 通過・0 失敗。relations 25/25'],
    ['compute-sanitizer racecheck（段階 1、段階 2）', '危険 0 件'],
    ['リリースビルド bec_rev2（-DDEBUG なし）の関連 pytest', '59 通過、2 スキップ'],
], [5.0, 4.0], 13, notes='VER-0043・0044、workreport 5 章。環境: RTX A6000（sm_86）、CUDA 12.3。回帰の基準・候補は同じフラグ（-DDEBUG）。')

add(12, '独立レビューの結果', [
    '段階 1 の数値・GPU レビューで BLOCKER 1 件: gpu_sum_bec_dev_error で、カウントのループと平均のループの間に __syncthreads() がなく、共有メモリの競合があった → 修正し、racecheck で危険 0 件',
    '段階 1 の MINOR: ヘッダーの桁、予測モードでの誤判定、nan の検証漏れ → 修正し、拒否試験を追加',
    '段階 2: 数値・API とも BLOCKER・MAJOR なし。MINOR（ペアのないバッチで rmse_dz = 0 になる点の記載、貢献者の記載）は修正・文書化',
    '人が判断した点: 新しい印と新クラス、lambda_d との併用拒否、相対誤差版なし、id の一意性',
], size=15, notes='workreport 5.3 節、VER-0043・0044。独立レビューは実装者と別系統の agent（numerical-gpu-reviewer、api-compat-reviewer）。')

add_table_slide(13, '配布物と依頼元との連絡', [
    ['項目', '内容'],
    ['配布物', '/home/katouda/bin/GPUMD/bec_rev2/（gpumd、nep、tb、SHA256SUMS、README.md）。develop 2b8122bf、リリースビルド、sm_86、CUDA 12.3'],
    ['既存ビルド', 'bec_rev0 と bec_rev1 は変更なし。nep.txt の形式は同じで、bec_rev0 でも読める（予測が同一なことを確認）'],
    ['連絡', '問い合わせ、返信 2 通、完了連絡の下書きを作成。逆変換スクリプトは不要と確定（私の前提の誤りを、依頼元の回答と実測で訂正）'],
    ['依頼元の訂正', 'ペア数の記述を訂正（7 組、28 構造）'],
], [1.7, 7.3], 14, notes='workreport 6〜7 章。SHA-256 は bec_rev2/SHA256SUMS。')

add(14, '限界・未了', [
    '依頼元の実データ（R6-3 ctrl s1、bec_rev0）での効果（AC-1）は未確認',
    '複数 GPU でペアが分割されないこと（AC-5）は未確認（GPU は 1 枚）。HIP は未ビルド',
    'clang-format 19 は未実行（ローカルは 16.0.3、手で整形）。nep.restart のビルド間互換は未確認',
    'total に lambda_dz が含まれることを、テストで直接確認していない。ペアのないバッチなどの境界はテスト不足',
    'DR-010 のトレーサビリティは partial（実装済みとは報告しない）',
], size=17, notes='workreport 8 章。')

add(15, 'まとめと今後', [
    'lambda_z_dev と lambda_dz を実装。ずれに左右されない BEC の学習が可能。キーワードなしでは従来とバイト同一',
    '合成データでの検証、回帰 257/0、競合検査、独立レビューを通過。bec_rev2 として配布済み',
    '今後: 依頼元の実データで AC-1 を確認 → 複数 GPU と nep.restart の確認 → 必要なら HIP',
    '共同研究者へのお願い: 実データでの結果（loss.out の Zd-/dZ- 列と BEC 精度）のフィードバック',
], size=18, notes='workreport 10 章。')

prs.save(OUTFILE)
print('saved', OUTFILE, len(prs.slides), 'slides')
for w in warnings:
    print('WARN', w)
