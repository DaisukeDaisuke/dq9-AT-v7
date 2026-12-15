# dq9-AT-v7

日本版DQ9の **映像からの条件付き AT 下限** と、ふういんのほこら D04M02 の **初回出生** の操作探索。下限だけを進入ATとみなさない。窓を与えた場合も、全候補で同じ操作が成功しなければ `common: false` を返す。実走での成功を保証するものではない。

## 使い方

Python 3.11 以上、Node.js と手元の日本版 ROM が必要。出力はリポジトリ外に保存する。以下はシェル例。ROMを展開したデータや照合バンクを再配布しないこと。

```sh
python -m pip install -r requirements.txt
export ROM=/path/to/jpn.nds
python -m unittest -v

# 1回だけ。F05、F06用の照合画像をローカル生成
python -m rom.renderer.bank "$ROM" ../bank.npz --zones 20005 20006

# 入力ファイルの先頭から start 秒。元の配信レイアウト、左右2画面、上下2画面に対応
python dq9.py "$ROM" video ../capture.mp4 --seed 0x32741 --bank ../bank.npz \
  --maps F05 F06 --start 0 --seconds 40 --hz 6 --save ../observations.json --log ../detections.jsonl

# 誤検出や同時に重なった二重枠を確認・訂正した後も、映像を再読込せず計算できる
python dq9.py "$ROM" infer ../observations.json --seed 0x32741 --lower 0
```

`--seed` は起点の32bit状態。例は特定の録画用で、他のプレイにはそのまま使わない。`--lower` は最初のフィールドより前の**同じ乱数列**の下限。未知なら0。フレーム時刻は PTS、`--hz` は観測頻度であり内部更新頻度ではない。ROM対応の黒いマーカー候補は xz のQ12範囲で残す。位置確度がないまま出生nodeを一意に決めず、下限では全生成先と昼夜を許す。2標本連続の検出でも誤り得るので、自動結果は `proposals`。暗転後に同じ地図が戻っただけでは区間を増やさない。

最小の観測ファイル例：

```json
{"kind":"reviewed","episodes":[
  {"map":"F06","errors":0,"samples":[
    {"t":1,"boxes":[[51],[10,88]]},
    {"t":2,"boxes":[[51]]}
  ]}
]}
```

内側の配列は1体の種候補（ROM ID）、同一標本の異なる枠は別個体。同種再観測は二重加算しない。`errors` はその区間で無視してよい誤検出枠数の上限。各 episode は初期配置が空の通常単独フィールド。戦闘復帰で分けられるのは初期化を確認できた場合。容器登録と分布表読込みが成立するマップ進入だけ `"load":true` で別加算できる。再開時や既に数えた進入には付けない。敵がいない区間なら `samples:[]`。席を外していた時間・暗転・戦闘の長さを AT に換算しない。

`floor_end` は以上の前提での必要最小番号。`pairs` は緩和した説明例 [種ID, 種抽選番号 B]。実際に読んだ番号との断定ではない。`--stop` まで説明が見つからない場合は pairs=null、少なくとも stop+1。真値が窓内にあるという前提は使わない。種を取り違えたままではこの下限は使えない。

## 有限窓から操作比較まで

```sh
python dq9.py "$ROM" infer ../observations.json --seed 0x32741 --plan ../plan.json
python dq9.py "$ROM" spawn 34 --seed 1 --profiles '[{"ms":[33],"ticks":2}]'
```

計算例の plan.json（**実走値ではない**）：

```json
{"upper":20000,
 "fields":[{"gap":[0,0],"before":[0,5],"between":[0,4],"after":[0,2]}],
 "to_shrine":[1,3],"profiles":[{"ms":[33]},{"ms":[33,33,34]}]}
```

fields は episode と同数。単位は全て抽選数の閉区間。gap は前区間の末尾から進入まで（明示的な load 分を除く）。before は進入から最初に必要な group 抽選の**前**、between は必要な種抽選から次の必要な group の**前**、after は最後に必要な種抽選から判定点まで。未観測出生、移動・採取、待機中の失敗等を含めて上限をとる。枠が一つもなければ before/between/after の代わりに total を使う。独立に動き得る間隔とした外側の候補で、相関した不可能な組も残る。`"trace":true` は区間ごとに (Y, tail, end) を出し、現在 A=end の各要素から Z=A−Y、最後に必要な B=A−tail を戻せる。

to_shrine は最終判定点から D04M02 操作開始までの総消費幅。これを省けば窓の計算のみ。spawn は D04M02 開始候補を直接渡す単独検算。profiles は**同じ操作**で成立を要求する更新列。ms は周期、ticks は移動tick、clock は入口時計。horizon は最大更新数。wait_up_down は [入力なし,上,下] のゲーム更新数で、以後は離す。各操作・時計について初めて生成に成功するまでの抽選を数え、通常敵なら打切り。matched は全時計に共通で通る進入候補数。最多を優先し同数なら最悪時計を最小化。同じ候補全てに通らない操作は、確定した手順ではない。

[進捗・数理・出典](docs/progress.md) / [未解決事項と検証条件](docs/remaining.md)

## 分割動画・画像の確認

前から順に同じプレイの素材だけを指定する。manifest は次のような JSON 配列。offset は元の録画上でのクリップ先頭時刻、start はそのファイル内の開始秒。下記は架空の切り出し例。

```json
[
  {"file":"a.mkv","offset":100,"maps":["F01"],"seconds":15,"hz":4},
  {"file":"b.mkv","offset":200,"maps":["F05","F06"],"seconds":42,"hz":6}
]
```

```sh
python -m rom.renderer.bank "$ROM" ../multi.npz --zones 20001 20005 20006
python route.py "$ROM" ../multi.npz ../manifest.json ../work --seed 0x32741
python evidence.py ../manifest.json ../work/observations.json ../check
```

同じマップの連続する切り出しは統合し、暗転や欠損に消費を付与しない。明示的に別の初期化を確認済みのときだけ次のクリップを `"fresh":true` にできる。小さい地図には `"titles":true` で ROM の地名フォントを用いる。この場合も maps は候補を網羅する必要があり、同じ地名の複数候補がある場合は無理に決めない。スキャンする範囲は目的の判断時点以前に限る。

自動検出には壁や樹木の誤検出がある。**result.json は未確認の推定**。下限に使った最大同時数を確認するには check の画像を開き、壁などの枠は observations.json のコピーから外す。種ごとに同時数が最大の代表1標本だけを確認しても、errors=0、種の曖昧さなし、幾何条件なしの場合の下限の根拠になる。異なる時点で同じ個体を誤って加算しないため、地図初期化も確認する。修正後は `infer` で再計算する。出力ファイルを同じ場所に上書きしない。

### 任意の追加仮定

- **新規作成時の泉抽選が起点以降、通常採取の初期空状態での全走査が最初の対象区間より前に完了し、乱数列が再初期化されていない**と確認できたときだけ、観測ファイル直下に `"fresh_scan_before":true` を設定。通常地点数を ROM から数え、泉最早位置＋その2倍を既存 L と **max** で統合する。分かっていれば `"spring":0` など 0〜7 を併記可能。時計の再訪や特殊地点は加算しない。
- episode に `"calibration":{"x":[17,34],"z":[8,23],"anchor":[128,102],"error":2,"max_per_second":7}` 等を与えると、画面の足元位置・主人公マーカー候補から同じ種が同一個体であり得る過去へ辺を張る。各軸の pixel/世界単位、主人公基準の pixel、世界座標の追加許容誤差、最大移動量/秒。数値は未校正の例。両端の候補領域の最短距離でのみ移動不能を判断。時系列 DAG の最小パス被覆数を必要出生数の下限として使う。認識誤りや投影誤差がこの範囲を超える場合は無効なので既定はオフ。
