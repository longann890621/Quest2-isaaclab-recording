# Recording Workflow

這裡整理目前 Quest 2 錄製 demonstrations 的終端機流程。

## UDP / Quest bridge 錄製

Terminal A：

```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash

cd ~/ros2_ws/src/quest_bridge/src/quest_bridge_pkg/quest_bridge_pkg
python3 dual_main.py
```

或直接用：

```bash
bash scripts/start_dual_quest_bridge.sh
```

Terminal B：

```bash
cd ~/IsaacLab
./isaaclab.sh -p scripts/tools/record_gr1t2_quest2_demos.py \
  --task Isaac-PickPlace-GR1T2-Abs-Visuomotor-v0 \
  --dataset_file ./datasets/gr1t2_quest2_pickplace_visuomotor.hdf5 \
  --num_demos 20 \
  --num_success_steps 10 \
  --enable_pinocchio \
  --enable_cameras \
  --overwrite
```

或直接用：

```bash
bash scripts/record_pickplace.sh
```

## Isaac XR 沈浸式錄製

這個模式使用 Isaac Sim XR input，不透過 UDP bridge 作為輸入來源：

```bash
cd ~/IsaacLab
./isaaclab.sh -p scripts/tools/record_gr1t2_quest2_demos.py \
  --input-source isaac-xr \
  --xr-pose-space pose \
  --xr-initial-view robot-pov-cam \
  --task Isaac-PickPlace-GR1T2-Abs-Visuomotor-v0 \
  --dataset_file ./datasets/gr1t2_quest2_pickplace_visuomotor87878.hdf5 \
  --num_demos 1 \
  --enable_pinocchio \
  --enable_cameras \
  --overwrite
```

或直接用：

```bash
bash scripts/record_pickplace_xr.sh
```

## 輸出位置

預設資料集輸出到：

```text
~/IsaacLab/datasets/
```

本 repo 的 `.gitignore` 會排除 `.hdf5`，避免不小心把大型資料塞進 Git commit。
