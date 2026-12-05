# 給 Claude Code 的專案規則

瀏覽器端羽球動作分析 App，外加一套可選的 TrackNetV2 訓練流程。
完整來龍去脈、每個設計決策的理由、以及待辦事項，見
**[`docs/HANDOFF.md`](docs/HANDOFF.md)——動手前請先讀那份。**

## 指令

```bash
npm test                 # 31 項前端測試（node --test，無相依套件）
npm run dev              # http://localhost:5173（純靜態，無建置步驟）
npm run assets           # 選用：把 MediaPipe 執行環境與模型抓到本機 vendor/
python -m pytest -q      # 32 項 Python 測試（無 torch 時自動跳過 4 項）
bash scripts/build-site.sh   # 組出 site/，GitHub Actions 和 Netlify 都用這支
```

推到 `main` 會自動部署到 https://klmtseng.github.io/badminton-pose-tracker/

## 不要打破的約定

**座標。** 所有模組內部一律使用**未旋轉影像的正規化座標**（x, y ∈ [0,1]）。
距離與角度一律做長寬比校正（x 乘以 `ar = w/h`），否則 16:9 畫面會把所有角度壓扁。
**只有 `js/render.js` 知道像素、旋轉與鏡像**——這是直向／橫向都能正確運作的唯一原因。
不要在其他模組裡出現 `canvas.width` 或 `videoWidth`。

**統計量的單位。** `js/analysis.js` 的每個數值都除以該球員自己的身高。
小孩在網前、教練在底線，畫面上大小可能差兩倍；用像素量到的是「誰離鏡頭近」。
`tests/analysis.test.mjs` 有一項測試直接驗證這件事——同一組動作放大三倍，
統計結果必須相同。**不要為了方便而改回像素單位。**

**姿態後端是可抽換的。** `js/pose.js` 的 `create` / `detect` / `close` 介面是刻意留的，
之後要換 YOLO-Pose 或 MoveNet 不必動渲染與追蹤程式碼。新增功能時不要繞過它。

**訓練相依不進 CI。** torch 只在 `training/requirements.txt`，不在根目錄。
需要 torch 的測試用 `pytest.importorskip("torch")`，CI 只裝 `pytest numpy`。
**不要把 torch 加進會被 CI 安裝的地方**——那會讓每次 CI 多花十分鐘裝 CUDA wheel。

**驗證集按「片段」切，不按「幀」切**（`training/tracknet/train.py`）。
連續幀幾乎一樣，按幀切會讓近乎重複的畫面同時出現在訓練和驗證集，
分數漂亮但毫無意義。少於兩支片段程式會直接拒絕執行——那是刻意的。

## 動 UI 或錄影時要知道的

- `element.hidden = true` 曾經完全無效，因為 `.stage-controls` 等 class 的 `display`
  蓋過瀏覽器預設的 `[hidden]`。`styles.css` 有一條全域規則處理，不要移除。
- 來源（相機／螢幕擷取）可能在**錄影中**斷掉。`handleSourceEnded` 會先停錄影保留
  已錄內容再回到選擇畫面。不要把它改成直接呼叫 `showSourcePicker`——那個函式
  在錄影中會拒絕執行，結果是畫面凍結但 MediaRecorder 繼續錄靜止畫面。
- 錄影全程在記憶體，約每秒 2 MB（兩軌 8 Mbps）。警告門檻在 `MEM_WARN_BYTES`。
- `settings.js` 的 `sanitize()` 是信任邊界。`Number(null)`、`Number('')`、`Number([])`
  **全都等於 0**，而 0 對好幾個設定是合法值——所以只接受真正的數字，
  或非空白且能解析的字串。改這裡請先看 `tests/settings.test.mjs`。

## 寫測試的標準

這個專案的測試是用來**抓真 bug** 的，不是為了覆蓋率。既有測試每一項都對應一個
實際發生過或會靜默發生的失敗（尺度不變性、跨比賽檔名碰撞、空白數字欄位、
來源中途斷線）。新增功能時請照這個標準，並在註解寫清楚那項測試在防什麼。

雜訊相關測試使用固定種子的 PRNG，結果必須可重現——不要用 `Math.random()`。
