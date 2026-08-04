# Quest2 IsaacLab GR1T2 Demo Recording

這個專案是 Quest 2 在 IsaacLab 虛擬環境中錄製 GR1T2 demonstrations 的 GitHub 發佈包。

它不包含完整的 IsaacLab 或 Isaac-GR00T，也不取代原本的工作區。這裡主要保存：

- 錄製流程文件
- 可重複執行的 shell scripts
- Quest bridge 與 IsaacLab 錄製相關檔案的最終版快照
- HDF5 dataset 的產生與發佈說明

如果你是全新的使用者，請先完成下面的 prerequisites，再使用本 repo 的腳本。

## Prerequisites

### 必要

請先安裝或準備：

- Ubuntu / Linux workstation with NVIDIA GPU
- NVIDIA driver, CUDA, Isaac Sim / IsaacLab 所需 GPU 環境
- ROS 2 Humble
- NVIDIA IsaacLab
- Meta Quest 2
- Quest bridge ROS 2 workspace

預設路徑如下：

```text
~/ros2_ws
~/IsaacLab
```

本 repo 的腳本預設會使用這些路徑。如果你的路徑不同，可以用環境變數覆蓋，例如：

```bash
ROS_WS=/path/to/ros2_ws bash scripts/start_dual_quest_bridge.sh
ISAACLAB_DIR=/path/to/IsaacLab bash scripts/record_pickplace.sh
```

### 選用 / 後續流程

如果你要把錄好的 `.hdf5` demonstrations 拿去做 VLA training、policy evaluation 或 Isaac GR00T 相關流程，請另外準備：

```text
~/Isaac-GR00T
```

Isaac-GR00T 對「錄製 demonstrations」不是第一步必要條件，但對後續訓練與模型工作通常會需要。

## 這個 repo 和原始專案的關係

預期原始環境仍然放在：

```text
~/ros2_ws
~/IsaacLab
~/Isaac-GR00T
```

本 repo 則放整理後的文件、啟動腳本，以及目前工作區版本的程式碼快照，方便上傳 GitHub 與日後復現。

`scripts/` 裡的腳本預設會執行原始工作區中的檔案，例如：

```text
~/ros2_ws/src/quest_bridge/...
~/IsaacLab/scripts/tools/record_gr1t2_quest2_demos.py
```

`snapshots/` 裡的檔案是建立此 repo 時的最終版參考。新的使用者可以：

1. 先安裝 IsaacLab、ROS 2 Humble 與 Quest bridge。
2. 將 `snapshots/quest_bridge/` 作為 Quest bridge source 參考或複製到自己的 ROS workspace。
3. 將 `snapshots/isaaclab/` 中的檔案和自己的 IsaacLab 對應路徑比較或套用。
4. 再使用 `scripts/` 裡的腳本啟動 bridge 與錄製流程。

如果你直接修改 `snapshots/` 裡的 Python 檔，GitHub 會保存修改；但本機腳本預設仍會跑 `~/ros2_ws` 和 `~/IsaacLab` 裡的版本。要實際測試程式邏輯，請把修改同步到對應的原始工作區。

## 內容

```text
docs/                 使用流程、環境說明、任務說明
scripts/              常用啟動與錄製指令
snapshots/quest_bridge/
                      目前 ~/ros2_ws/src/quest_bridge 的源碼快照
snapshots/isaaclab/   Quest2/GR1T2 錄製相關 IsaacLab 檔案快照
datasets/README.md    HDF5 資料集產生方式與檔名說明
```

大型資料集沒有直接放進 Git。`~/IsaacLab/datasets` 目前是大型輸出目錄，請用 Git LFS、GitHub Release assets、Hugging Face Datasets 或其他外部儲存來發佈 `.hdf5`。

## 快速使用

Terminal A：啟動 Quest bridge。

```bash
bash scripts/start_dual_quest_bridge.sh
```

Terminal B：在 IsaacLab 錄製 demonstrations。

```bash
bash scripts/record_pickplace.sh
bash scripts/record_exhaustpipe_highpd.sh
bash scripts/record_nutpour_highpd.sh
```

Quest 2 沈浸式錄製：

```bash
bash scripts/record_pickplace_xr.sh
```

## 來源快照

建立此包時，快照來自目前檔案系統版本：

```text
Quest bridge: ~/ros2_ws/src/quest_bridge
IsaacLab:     ~/IsaacLab
```

參考 revisions：

```text
quest_bridge git HEAD: 076f712
IsaacLab git HEAD:     fd62d3c8d54
```

IsaacLab 當時有下列工作區修改，已用目前版本收進 `snapshots/isaaclab/`：

```text
scripts/tools/record_gr1t2_quest2_demos.py
source/isaaclab_mimic/isaaclab_mimic/envs/pinocchio_envs/__init__.py
source/isaaclab_mimic/isaaclab_mimic/envs/pinocchio_envs/nutpour_gr1t2_mimic_env_cfg.py
source/isaaclab_mimic/isaaclab_mimic/envs/pinocchio_envs/pickplace_gr1t2_mimic_env.py
```

## 常見流程

1. 確認 ROS 2 Humble 與 `~/ros2_ws` 已建置完成。
2. 啟動 Quest bridge，讓 Quest 2 控制器資料進入電腦端。
3. 另一個終端機啟動 IsaacLab 錄製腳本。
4. 每個任務錄製完成後，到 `~/IsaacLab/datasets` 找對應 `.hdf5`。
5. 若要上傳 GitHub，先不要直接加入 `.hdf5`，改用 `datasets/README.md` 描述或外部資料集儲存。

更多細節請看 `docs/recording_workflow.md`。
