# dq9-AT-v7

日本版DQ9の **映像からの現在ATの同定**、または同定できないときの候補・下限の推定。識別の後に、対象状態からふういんのほこら D04M02 の初回出生を比較できる。下限を現時点のATとは扱わない。全AT候補に共通の操作を探すことを同定・認識の基準にしない。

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

## 有限窓の同定と既知ATの出生検算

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

to_shrine は最終判定点から D04M02 操作開始までの総消費幅。通常の infer はこの値を設定しても操作探索を行わない。spawn は D04M02 の既知開始ATを一つ渡す単独検算。残りは旧 `legacy_spawn_study:true` の比較条件。profiles は**同じ操作**で成立を要求する更新列。ms は周期、ticks は移動tick、clock は入口時計。horizon は最大更新数。wait_up_down は [入力なし,上,下] のゲーム更新数で、以後は離す。各操作・時計について初めて生成に成功するまでの抽選を数え、通常敵なら打切り。matched は全時計に共通で通る進入候補数。最多を優先し同数なら最悪時計を最小化。同じ候補全てに通らない操作は、確定した手順ではない。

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

## 映像の位置・生成・移動を同じ履歴として絞る

```sh
python burst.py "$ROM" ../observations.json ../detections.jsonl ../model.json --seed 0x32741 >../result.json
```

`video` の観測 JSON とログから、各 episode の `samples` にある全枠を同時に要求する。誤検出は入力のコピーで訂正する。自動採用の誤りを見逃すと候補を落とす。以下は映像先頭を0秒とする**設定例**。実ファイルの開始・判定時刻に置き換える。

```json
{
  "fields": [
    {"episode":0,"entry":[0,20000],"starts":[0,0.1],"cut":14,"end":14,
     "dx":[-4096,0,4096],"dz":[-4096,0,4096],"angles":[-512,0,512],
     "heights":[12288],"tod":[0,1],"cycles":[[33],[33,33,34],[34]],
     "camera":{"anchor":[128,103],"x":[16,32],"z":[8,21],"error":3},
     "moving":true,"later":{"no_new":[0,0]}},
    {"episode":1,"entry":[0,22000],"starts":[16,16.1],"cut":36,"end":36,"gap":[0,3],
     "dx":[-4096,0,4096],"dz":[-4096,0,4096],"angles":[-512,0,512],
     "heights":[12288],"tod":[0,1],"cycles":[[33],[33,33,34],[34]],
     "camera":{"anchor":[128,103],"x":[16,32],"z":[8,21],"error":3},
     "moving":true,"later":{"no_new":[0,0]}}
  ],
  "to_shrine":[1,3],"profiles":[{"ms":[33]},{"ms":[33,33,34]}]
}
```

- `entry` は処理対象の AT 範囲。2区間目以降は前の末尾から `gap` だけ進めた全候補を収めること。`to_shrine` は最後の判定点後から操作の起点までの**総**消費。容器等の既知分を含め二重に足さない。
- `starts` は空配置の0更新目、`cut` はこのモデルで進める最終時刻、`end` は次への接続時刻（秒）。`dx,dz,heights` はQ12、`angles` は周期25736の方向補正。単一マーカーの中心系列を補間し、同じ補正を全時刻に適用する。カメラは上記の幾何条件と同じ単位。直下（fields と同じ階層）で `"shared":["dx","dz","angle"]` とするとマップをまたいで同じ値を要求する。固定誤差と認定できなければ指定しない。
- `cycles` は生成に使う真のms列。個々の fields に有効msの周期 `"effective_ms":[33,33,34]`（省略時は真のmsと同じ）、敵移動tickの周期 `"ticks":[2,2,2]`（既定2）を指定可能。`"extra":{"31":2}` は31更新目の生成後・敵移動前に2消費という仮定。定数を重ねる機能であり、採取の可否を推定したものではない。
- `moving:true` は F05/F06 の平地・低戦力側の仮説。1体でも候補があれば隣接先選択で消費する。空間的に近いだけで同一とはせず、出生・現在占有・移動目標・slot・状態履歴を分け、画面外も残す。1標本につき各slotの割当は高々1回。同一個体の再表示は元の抽選位置で照合する。
- `moving:false` は敵の移動・消滅を無視できる短い区間専用。後半の観測は、残った過去の個体で説明するか未観測出生を足すかを分岐する。cut より end が後なら `later` に `before,between,after` を追加する（単位は plan と同じ）。`no_new` は必要な新規個体ゼロの場合の追加消費範囲。cut=end の通常例では [0,0]。
- `Z` はその区間の入口、`A` は cut での現在、`end_A` は接続時点。各段階の集合は**その時点まで**の支持。`"trace":true` を各 field に指定すると、補正・時計の組合せごとに相対 Y、生存個体の [出生node,group,種抽選の相対番号]、元の入口のビット集合 Z_hex を保存。位置・群・種が観測と両立しても、未試行経路を排除できない。支持0は設定した有限モデルの不整合でありゲームの不可能証明ではない。

検証値は [開発記録](docs/progress.md)、制約と未解決事項は [やり残し](docs/remaining.md) を参照。

## 旧Q12移動と1倍速ファイル再生（現行の分離入力は下記）

```sh
python live.py "$ROM" ../capture.mp4 ../bank.npz ../model.json --seed 0x32741 --hz 15 >../replay.json
```

上の model.json の各 field に `"map":"F05"` のように対象名を足す。入力時刻は元ファイル基準。F05 と F06 の順に空の進入から始まる映像を想定。開始時点、終了時点、マップ間の消費範囲はシナリオの条件で、映像からの自動確定値ではない。後の敵の結果の逆流を防ぐため、各 field の end で観測を切り、すぐ別スレッドでその区間の推論を始める。後段にはその結果だけを渡す。

既定は先のフレームの観測を PTS まで待つ。入力済みの録画を使う計測であり実機キャプチャや入力注入ではない。preload_s はROM等の準備、output_s は各フィールドの結果、decision_s は操作比較終了（いずれも準備後の再生開始基準）、total_s は準備込み。録画の一括確認時は `--unpaced` で待たずに処理できる。

地図の単純補間に代え、field に次のように `walk` を足すと、ROMの進入点から移動を実行して単独マーカーの範囲外に出た軌跡を棄却する。例：

- F05: `"walk":{"source":"data/map/looladata.bin","lead_ms":700,"wait":9,"yaw":0}`
- F06: `"walk":{"source":"F05","lead_ms":700,"wait":3}`

初速0、wait 更新の無入力、初期方位 yaw（warpに無いとき必須）。各更新で lead_ms 先の平滑化したマーカー位置をタッチ方向の提案に使う。参照は cut 以前のみ。dx,dz,angles は**提案への補正**になり、シミュレートした物体位置・回転角を後から動かさない。ticks は主人公にも使う。高さは別の仮定のまま。地図の候補数が marker_cap（既定1）以下の標本で少なくとも1個の候補範囲に入ることを要求。任意の slack はQ12の許容拡張（既定0）。この推定方向列は入力の一例。全ての可能な入力を網羅していない。

## 旧実験：境界消費の感度比較（現在の同定経路とは別）

```sh
python controls.py "$ROM" ../replay.json --seed 0x32741 --gap 1 3 \
  --profiles '[{"ms":[33]},{"ms":[33,33,34]}]' >../actions.json
```

`replay.json` の代わりに burst.py の複数フィールド結果、または plan を与えた infer の結果でもよい。最後の判定時点から操作開始までの**全て**の消費差と、指定した全ての時計・入力遅れに耐える操作を各親候補に求める。profiles の `input_delay` は先頭に追加する無入力更新数、ticks は整数か周期。

`recommended` は**全親に共通**する場合に限る。`conditional_groups` は親候補を後で絞れた場合用の操作表（その親で探索した中の最短最悪時刻）。`subset_input` は最大支持の比較専用。いずれも [待ち,上,下] を1〜2組並べた更新数で、最後は解放。`--short` は1組の6721通りのみ。既定は短い解放後の再入力も含む15361通り。未解決の親を捨てて判断しないこと。各入口で別々の操作を許せば成功できる場合も、消費差を知る手段がなければ同じ操作にはまとめられない。

## 旧実験：時計の全順序と入力受付の感度比較

model.json の直下で `profiles` の代わりに `"all_33_34":[0,1]` を指定できる。これは**ほこら内の初回出生だけ**で、2tick固定・時計0・他消費なし、入力受付遅れを0と1更新の両方としたときに、各更新の真のmsが33または34である全順序を調べる指定。旧実験を再生する場合に限り、`"legacy_spawn_study":true` と `"policy":true` を明示すると、live.py、burst.py から直接 controls.py と同じ親別操作表を出す。比較に使った代表時計の列も出力する。最大支持部分が128入口以下なら `subset_witness` に非圧縮再計算で確認した初回の [B,raw]・更新・最悪時間を残す。

```sh
python controls.py "$ROM" ../history-a.json --alternate ../history-b.json \
  --seed 0x32741 --gap 1 3 --all-33-34 0 1
```

alternate は同じ映像・同じ末尾・同じ起点の別シナリオの結果を**和集合**で追加する。シナリオがどれか確定していない場合の操作比較用。別録画の同名マップを混ぜない。

## 採取の再訪が重なる条件を調べる

モデルの追加設定例（**実走での位相ではない**）：

```json
{"pickup":{"no_harvest":true,"special_off":true,
 "spring_draw":1,"first_at":1,"skips":{},
 "visit":30,"next_site":0,"elapsed_s":40}}
```

- `pickup` は複数 field 設定の直下に追加。通常枠の初回走査後、個別採取なし・特殊枠無効・再初期化なしの場合に限る。初回の泉抽選番号、初回の通常枠処理前の AT、通常枠ごとの直前に入った余分な消費（skips のキーは十進の地点番号）を指定する。初回の各地点で個数を引いた番号を復元し、満杯だった地点を30回目の再訪対象から外す。泉グループも分かっていれば spring に指定して整合を検査できる。入力ATの既知下限には既に通過した分を二重加算しない。
- visit は次に処理する再訪回数（初回の次が1）、next_site は次の走査index（0なら時計待ち）、elapsed_s は先頭の field の前の共有時計秒。初回完了後から再訪59まで対応。進行は実効msを float32 秒に変換して加え、60秒に達したら0に戻す。100枠の走査は1更新に1枠ずつ、抽選は生成の後・敵移動の前。残量を独立な0/2で選ばない。
- 全ての field で cut=end、later.no_new=[0,0] が必要。2番目以降では `"gap_calls":[]` のように境界で採取更新に渡る実効ms列を明示する。gap はこの列が生じさせる消費を**除く**範囲。最後の判定後だけは `to_shrine` が全消費込みの範囲。初回位置、位相、採取状況が不明なら固定値を実測値とみなさず、別々に試したシナリオの結果を合わせる。多数の仮説を1本の実走履歴と混同しない。
- 下限の幾何条件では `"by_species":{"10":3.5},"travel_slack":1` のように個別の速度上限と区間ごとの移動余裕（世界単位）を calibration へ追加できる。速度・位置の上限が正しいときにのみ、同一個体では移動不能だったことを下限に使う。

## 分離した映像認識とClang DAG

```sh
mkdir -p ../build-v7
clang++ -std=c++20 -O3 -fPIC -shared native/field.cpp -o ../build-v7/libdq9v7.so
export DQ9_FIELD_LIB="$PWD/../build-v7/libdq9v7.so"

python -m vision.stream "$ROM" ../clip.mkv ../bank.npz --seconds 45 --hz 15 --pace \
  | python engine_stream.py "$ROM" ../model.json --seed 0x32741 > ../live-result.jsonl
```

`vision.stream` は各画面を256×192へ整えてから、ROMフォント照合、ROM地図との位置合わせ、移動方向、敵候補を時刻付きJSONLで出す。ひとつの映像標本に `t`、`map`（候補地図、位置候補 `xz`、直近のマーカー変化の時刻幅）、`arrow`、`hits`。誤検出があり得るので地図・敵・不在を当然の事実としない。任意の `--clock` は表示変化の時刻候補、ゲームの正解時計ではない。映像からの出力を保存して、同じJSONLからエンジンのみ再実行できる。

`engine_stream.py` では対象の各 field に `map` と `entry_offsets`（初見PTSに対する入口仮説の秒補正の配列）を指定。既存のfield設定のうち入口・終了PTSは観測の区間から作る。地図間の読み数の `gap` は別途与える。 `max_transition_seconds` は指定した場合の未観測区間の上限、`close_on_missing` は明示したときだけ欠測を終端候補とする。離れた別マップから誤って親を継がない。C++はMKVや映像用の画面配置を入力にしない。別の入力方式は未実装。

`terrain` と `actor_ground` は検証したマップの静的地表だけ。 `hero_node` は `l1`（対象フラグ成立側）／`adjacent`（通常の隣接更新側）の感度試験。 `party_lags_ms` は過去の主人公位置を同行者へ代入する**近似**。4人パーティの位置は計測できる場合に各更新で渡す方が正確で、ない場合は単独の結果を4人プレイの結論にしない。 `floor_stream.py` は同じJSONLを使う別の緩和下限。明示的な `fresh_first`、`fresh_links`、`confirmed_loads` を与えて、確認していない新規進入や容器数を増やさない。

選択した条件をまとめて再計算する場合、`controls.py` は `engine_stream.py` が出したJSONLの decision 行にも対応する。`--alternate` で同じ終点の候補集合を和集合にできる。証拠の採用状況や境界条件が本文で異なることを確認する。

Dパッドの既知の手渡し状態を別途検査するための任意設定: `--initial-clock`（最初の生成試行より前のms）と `--shrine-drive`（受付遅れ、速度、方位、初期キー、移動前生成のJSON）。例えば `{"speed":0,"input_lag":0,"generation_before_move":true}` は、静止していると確認できた場合の設定であり映像からの推定ではない。実録をこの前提に固定しない。`walk.instant_target` は屋外の目標方向への変位を仮定する感度試験。

現在の `engine_stream.py` は `purpose: identify_at` を返し、操作探索は呼ばない。 `at_result.at_s` は動画内の判定点。`candidates` は有限窓・位置／時計／境界の仮説に依存する。`identified_at` はそのモデル内で一意の場合だけで、`assurance` は `finite_conditional`。 `possible_interval` を前提に依存しない下限と混同しない。D04M02までの消費差が不明なら、現在ATが1件でも `identified_shrine_entry` は空。

知りたい状態のATと起点が判明した後に、単一ATを `dq9.py ... spawn` へ入力して検査できる。開発記録中の全候補共通操作の比較やwarm_shrineは旧実験であって、同定の成功条件ではない。

映像の部分色補助は `--pigment --corroborate`。通常のAT推論は、全体ROMテンプレートだけでは同じ種を十分に支持しない `appearance_path=pigment_only` を必須観測から除く。除いた件数は各マップの `provisional_omitted`。明示的な比較用 `allow_provisional:true` を指定しない限り、色だけを根拠に枝を落とさない。 `--stable-marker` は初回／再捕捉のマーカーを2標本で確認する試験、 `walk.marker_clock` は時刻区間で物理軌跡と観測セルの共通偏りを測る診断であり、枝は削らない。 `enemy_geometry:false` は敵の位置を使わない情報量比較専用。
