# quest_bridge_pkg

Quest 手把遙操作到 ROS2 的橋接節點，主要用途是：
- 接收 VR 手把姿態與按鍵
- 發佈機械手臂目標位姿與夾爪命令
- 發佈 imitation learning 用的低維資料（`/robot_state`）

資料錄製目前以 `/feedback_states.tool_pose` 產生 `eef_pos` / `eef_quat`，並以
`/feedback_states.ee_digital_output[0]` 作為 gripper 狀態來源。

## 1) 怎麼操作（最重要）

### 啟動

1. 在 `ros2_ws` 編譯：

```bash
colcon build --packages-select quest_bridge_pkg
```

2. 載入環境：

```bash
source install/setup.bash
```

XR 模式另外需要把 Python 圖形/OpenXR 套件裝到 `ros2 run` 實際使用的系統 `python3`：

```bash
python3 -m pip install --user glfw pyopenxr
```

3. 啟動節點：

```bash
ros2 run quest_bridge_pkg quest_bridge_node
```

若要切到鍵盤控制模式：

```bash
ros2 run quest_bridge_pkg quest_bridge_node --input-mode keyboard
```

若要使用自動循環錄製模式（無 VR / 無人手把，僅由節點按預設 pose 流程做 reach / grip / lift / release）：

```bash
ros2 run quest_bridge_pkg quest_auto_cycle_node
```

`quest_auto_cycle_node` 共用 `quest_bridge_pkg.ros_interface` 的 obs / action / gripper 定義，輸出 topic 與 `quest_bridge_node` 一致；可透過 `--arm-control-mode`、`--control-rate-hz`、`--obs-action-rate-hz`、`--hover-distance-m`、`--path-step-m`、`--rotation-step-deg`、`--reset-x/-y/-z` 等 CLI 參數調整循環行為，並用 `--dry-run` 在未啟動 ROS 的情況下預跑流程。

若要限制自動錄製流程，可用 `--max-cycles` 設定最大錄製次數，或用 `--max-time` 設定最大錄製時間（分鐘）。也支援直接用 `--target-time HH:mm:ss` 指定完成時間；若同時設定 `--max-time` 與 `--target-time`，會以 `--target-time` 為準。若 `--target-time` 早於目前時間，會自動視為隔日同一時刻。終端進度摘要會分開顯示「最大錄製次數」與「完成時間」兩種條件；當錄製速度穩定後，只保留較早完成的那個條件。完成時間條件會另外顯示預計完成錄製筆數。

若直接在互動式終端執行，長時間動作階段會用單行狀態列在同一位置持續覆寫；若輸出被 pipe、重導向或抓 log，會自動退回原本的逐行輸出，方便 `grep`、記錄與除錯。

看到終端顯示 `Running. Press B to anchor.` 後即可操作。

如果在啟動初期就看到 `OpenXR session creation failed`，先確認：

- SteamVR 已經被設成目前的 OpenXR runtime
- 頭顯 / ALVR 裝置已經喚醒並進入 SteamVR
- 查看 `~/.steam/steam/logs/vrserver.txt` 是否出現 `LoadActionManifest failed`
- 先用其他 OpenXR sample / app 驗證 SteamVR runtime 本身可正常建立 session

此節點目前會建立隱藏的 OpenGL 4.3+ context；在這台機器上 SteamVR 2.15.6 回報的需求範圍為 OpenGL 4.3 ~ 4.6。

---

### 手把操作對應

- **B 鍵**：做 anchor / 校正（設定 teleop 起始基準）
- **按住 Trigger**：開始輸出運動（會以固定頻率發佈）
- **A 鍵**：切換夾爪開/合命令

### 鍵盤操作對應

- `LEFT / RIGHT`：`x - / x +`
- `UP / DOWN`：`y + / y -`
- `Q / E`：`z + / z -`
- `R`：重置手臂到預設 TM pose
- `K`：切換夾爪開 / 合
- `X` 或 `ESC`：結束

鍵盤模式的 TM 指令步長可用以下參數調整：

- `--keyboard-step-mm`
- `--keyboard-z-step-mm`

---

### 什麼時候會寫一筆資料到 `/robot_state`

必須同時滿足：

- 已完成 anchor（有按過 B）
- Trigger > 0.5
- 到達發佈週期（目前 10 Hz）
- 不是該段的第一幀（第一幀只建立前一幀基準，不寫資料）

此外，若當下拿不到 feedback / TF，該筆會略過。

---

## 2) Topic 輸出

- `/target_pose` (`robot_interface/TargetPose`)
- `/gripper_command` (`robot_interface/GripperState`)
- `/robot_state` (`quest_bridge_msgs/RobotState`)  ← Dataset 主要資料

---

## 3) obs / action 定義與格式

本 package 目前以 `/robot_state` 的 message 輸出低維資料：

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

目前 `quest_bridge_pkg.ros_interface.pub_for_hdf5()` 會填入 `actions`、
`eef_pos`、`eef_quat`、`eef_rot6d`（僅 `rotation_6d` 模式）、`gripper_pos`。
`joint_pos`、`joint_vel`、`joint_torque`、`tcp_speed`、`tcp_force` 是 message contract
保留欄位，目前 publisher 端保持空陣列。

---

### 3.1 Observation (`obs`)

`obs = robot_feedback`

包含：

- `eef_pos` : `[x, y, z]`
- `eef_quat`: `[qx, qy, qz, qw]`
- `eef_rot6d`: `[r1x, r1y, r1z, r2x, r2y, r2z]`，僅 `rotation_6d` 模式填入
- `gripper_pos`: `[g]`

來源：

- `eef_pos`, `eef_quat`：`/feedback_states.tool_pose`
- `gripper_pos`：`/feedback_states.ee_digital_output[0]`

目前數值定義：

- `gripper_pos = [1.0]` 表示夾爪「開」
- `gripper_pos = [-1.0]` 表示夾爪「夾」

`gripper_pos` 與 `action[6]` 使用完全相同的二值定義，不做額外 re-map。

---

### 3.2 Action (`action`)

XR 模式下：

`action = robot_feedback_t - robot_feedback_(t-1)`

Keyboard 模式下：

`action = keyboard_command_t`

格式固定為 7 維：

```text
[dx, dy, dz, droll, dpitch, dyaw, gripper_state]
```

若使用 `rotation_6d` 記錄格式，`actions` 會改為 10 維：

```text
[dx, dy, dz, r1x, r1y, r1z, r2x, r2y, r2z, gripper_state]
```

XR 模式其中：

- `dx,dy,dz`：連續兩幀末端 feedback 位置差
- `droll,dpitch,dyaw`：連續兩幀末端 feedback 姿態差，先做 quaternion delta，再轉 `xyz` Euler
- `gripper_state`：目前這一幀的夾爪開合狀態

Keyboard 模式其中：

- `dx,dy,dz`：直接使用鍵盤輸出的平移 command
- `droll,dpitch,dyaw`：目前固定為 `0`
- `gripper_state`：使用當下的 gripper command/state

註：鍵盤模式送給 TM 的 `Move_PTP` 指令單位是 `mm`，但為了和現有 feedback-based dataset 位置量綱一致，寫進 `/robot_state.actions` 的 `dx,dy,dz` 會轉成 `m`。

目前 `gripper_state` 數值定義：

- `1.0` = 開
- `-1.0` = 夾

目前 action 不再做 deadband threshold；只要 feedback 有變化，就會直接反映在前 6 維 action。

> 註：第一幀不會輸出 action，因為沒有 `t-1` 可做差分。

---

## 4) timestep 對應關係

對於時間步 `t`：

- `obs_t = robot_state_t`（真實 feedback）
- XR 模式：`action_t = robot_feedback_t - robot_feedback_(t-1)`
- Keyboard 模式：`action_t = keyboard_command_t`

---

## 5) 快速檢查建議

1. `ros2 topic echo /robot_state` 檢查是否持續有資料
2. 按 B 後再按住 Trigger，確認 `actions` 開始更新
3. 按 A，確認 `actions[6]` 在 `1.0/-1.0` 間切換
4. 確認 `/feedback_states` 持續更新，且 `tool_pose` 與 `ee_digital_output[0]` 有值

---

## 6) 常見問題

- 沒資料：通常是還沒按 B、沒按 Trigger、或 TF 不存在
- `gripper_pos` 一直不變：檢查 `ee_digital_output[0]` 是否有正確更新
- `/robot_state` 掉點：可能是當幀 feedback/TF 不可用，程式會跳過該筆
