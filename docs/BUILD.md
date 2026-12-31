# 作り直し方

Python のスクリプトがゲーム用のファイル（KN5 など）を直接書き出します。Windows 11、Python 3.12 で確かめています。

## 準備

```powershell
python -m pip install -r requirements.txt
```

Assetto Corsa がこの PC に入っている必要があります（運転手の人形と、音ファイルの枠を読みます）。

## 作る

```powershell
python cars/mira_l275s/build.py --sound --install
```

`cars/mira_l275s/build/bm_daihatsu_mira_l275s/` に車を作り、ゲームに入れます。`--install` を外すと作るだけです。
最初の1回は、エンジン音の計算に約2分かかります。

- ゲームの場所は Steam の設定から自動で探します。見つからないときは、環境変数 `AC_ROOT` に `assettocorsa` フォルダを書いてください
- 音ファイルは、ゲームに入っている `tatuusfa1` の音ファイル（公式の改造キットの見本と同じ物）を枠にして、エンジン音を差し替えて作ります
- 形を変えたときは `--bake` を付けると、やわらかい影を計算し直します（Blender が必要。4.5 で確かめています。場所は環境変数 `BLENDER` に `blender.exe` を書いてください）

| ファイル | 中身 |
|---|---|
| `physics.py` | 走りの数字すべて。単独で動かすと、ロールとブレーキの計算結果が出ます |
| `shape.py` `body.py` | 車体の面と、窓・ランプ・グリルの切り出し |
| `wheels.py` `interior.py` `cabkit.py` `cabpaint.py` | タイヤとホイール、車内 |
| `lamp.py` | ヘッドランプ |
| `driver.py` | 運転手の姿勢と腕の動き |
| `hands.py` | CSP 用の左手とレバーの動き（`extension/hands.lua` を書き出します） |
| `emblem.py` | エンブレムと、選択画面のアイコン |
| `textures.py` `atlas.py` `bake.py` | 色、模様、メーター、影 |
| `kn5car.py` `dds.py` | ゲーム用の形式で書き出す道具 |
| `tools/sound.py` `tools/engine_loops.py` `tools/bank.py` | エンジン音の計算と、音ファイルの組み立て |
