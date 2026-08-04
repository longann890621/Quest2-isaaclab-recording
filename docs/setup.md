# Setup

本專案假設你原本的工作區維持不動：

```text
~/ros2_ws
~/IsaacLab
~/Isaac-GR00T
```

## ROS 2 / Quest bridge

Quest bridge 使用 ROS 2 Humble 與你目前的 `~/ros2_ws`：

```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash
```

啟動單一路徑：

```bash
cd ~/ros2_ws/src/quest_bridge/src/quest_bridge_pkg/quest_bridge_pkg
python3 main.py
```

啟動雙控制器路徑：

```bash
cd ~/ros2_ws/src/quest_bridge/src/quest_bridge_pkg/quest_bridge_pkg
python3 dual_main.py
```

對應腳本：

```bash
bash scripts/start_quest_bridge.sh
bash scripts/start_dual_quest_bridge.sh
```

## IsaacLab

IsaacLab 保持在：

```text
~/IsaacLab
```

錄製腳本會從 `~/IsaacLab` 執行：

```bash
cd ~/IsaacLab
./isaaclab.sh -p scripts/tools/record_gr1t2_quest2_demos.py ...
```

如果你的 IsaacLab 不在家目錄，可以用環境變數指定：

```bash
ISAACLAB_DIR=/path/to/IsaacLab bash scripts/record_pickplace.sh
```

如果你的 ROS workspace 不在家目錄，可以用：

```bash
ROS_WS=/path/to/ros2_ws bash scripts/start_dual_quest_bridge.sh
```
