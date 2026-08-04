# Quest2 IsaacLab GR1T2 Demo Recording

這個專案是 Quest 2 在 IsaacLab 虛擬環境中錄製 GR1T2 demonstrations 的 GitHub 發佈包。

它不取代也不搬動原本的工作區。預期原始環境仍然放在：

```text
~/ros2_ws
~/IsaacLab
~/Isaac-GR00T
```

本 repo 則放整理後的文件、啟動腳本，以及目前工作區版本的程式碼快照，方便上傳 GitHub 與日後復現。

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
