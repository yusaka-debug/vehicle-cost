# のりもの維持費（vehicle-cost） — Claude 向けの作業ルール

PC でもクラウド（claude.ai/code）でも、このファイルのルールで作業する。経緯と最新の状況は [HANDOVER.md](HANDOVER.md)、構成は [PROJECT_STATUS.md](PROJECT_STATUS.md)。

## アプリ
- ビルド不要の PWA（素の HTML/CSS/JS、ES modules）。`index.html` を開けば動く
- 公開: GitHub Pages（main ブランチの直下）→ https://yusaka-debug.github.io/vehicle-cost/
  main に入った時点で公開中のアプリが更新される（使っているのは作者だけ。2026-12-31 時点で友達は使っていない）
- 動作確認: リポジトリ直下で `python -m http.server 8765` → http://localhost:8765/

## 最優先の方針
- **PC でも携帯でも同じデータが同じように見えること。** PC 幅（900px 以上）とスマホ幅（375px）の両方で表示を確認する
- 新しく保存する情報は必ず同期の対象にする（記録・設定の `extra` に入れる。ファイルは `extra.files` 形式で `js/sync.js` の `syncFiles` が Drive へ上げる）
- 端末の保存名（localStorage `jb7rc.*`、IndexedDB `jb7rc-files`）は変えない。保存データの形を変えるときは古いデータも読めるようにする（PC と携帯に古いデータが残っている）

## 版の上げ方
- 変更したら `js/data.js` の `APP_VERSION` と `sw.js` の `VERSION`（`jb7rc-x.y.z`）を**両方**上げる（上げないと携帯に古い画面が残る）
- 新しい js ファイルを足したら `sw.js` のキャッシュ対象にも足す
- HANDOVER.md の「現在 vX.Y.Z」と変更点を更新する

## 公開・コミットのルール
- **main への push（PR のマージを含む）は、ユーザーが「push」と言ったときだけ。** クラウドでは作業ブランチにコミットして PR を作るところまで。マージはユーザーが決める
- コミットの作成者メールは GitHub の noreply（`298628146+yusaka-debug@users.noreply.github.com`）
- **このリポジトリは public。** 個人の記録・金額・ローンの内容・実名・会社名・同期先 URL・合言葉は、コード・資料・コミットメッセージ・PR に書かない
  - テスト用の個人データはローカルの `.local-test/`（git 管理外）だけに置く。クラウドには無いので、確認は架空のデータで行う
- 同期先（Google Apps Script の URL と合言葉）はユーザー本人の端末の設定にだけある。クラウドからは同期先に触れない

## 返答
- ユーザーへの説明は日本語。専門用語は避けて、何が変わったか・どう確認したか・未確認のことを書く
