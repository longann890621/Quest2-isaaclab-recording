# quest_bridge_msgs

`quest_bridge_msgs` 定義 Quest VR bridge 與資料錄製流程使用的自訂訊息。

## 目前定義的訊息

### `quest_bridge_msgs/msg/RobotState`

```text
std_msgs/Header header
float32[] actions
geometry_msgs/Point eef_pos
geometry_msgs/Quaternion eef_quat
float32[] eef_rot6d
float32[] gripper_pos
float32[] joint_pos
float32[] joint_vel
float32[] joint_torque
float32[] tcp_speed
float32[] tcp_force
```

## 用途

- 記錄 imitation learning / teleoperation 的低維狀態
- 將 action、末端姿態、gripper 狀態、joint / TCP 狀態打包成單一 message
- `eef_rot6d` 用於 `rotation_6d` 記錄格式；未使用時可保持空陣列

## 主要使用者

- `quest_bridge_pkg`
- 任何需要訂閱 `/robot_state` 的資料錄製或 downstream 處理工具

## 建置

在 ROS 2 工作區根目錄執行：

```bash
colcon build --packages-select quest_bridge_msgs
source install/setup.bash
```

## 檢查介面

```bash
ros2 interface show quest_bridge_msgs/msg/RobotState
```
