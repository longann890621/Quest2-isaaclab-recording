# Source Snapshots

此 repo 包含一份建立時的程式碼快照，讓 GitHub 上可以看到你目前最終版的相關檔案。

## Quest bridge

來源：

```text
~/ros2_ws/src/quest_bridge
```

快照：

```text
snapshots/quest_bridge/
```

不包含：

```text
.git/
src/build/
src/install/
src/log/
```

也就是保留 ROS package source，不保留建置產物與 git 內部資料。

## IsaacLab

來源：

```text
~/IsaacLab
```

快照：

```text
snapshots/isaaclab/
```

包含 Quest2/GR1T2 錄製直接相關的工具檔，以及建立時 IsaacLab 工作區中已修改的檔案。

```text
scripts/tools/record_gr1t2_quest2_demos.py
scripts/tools/run_gr1t2_scene_stream_to_quest2.py
scripts/tools/stream_isaacsim_desktop_to_quest2.py
scripts/tools/view_gr1t2_quest2_xr.py
source/isaaclab_mimic/isaaclab_mimic/envs/pinocchio_envs/__init__.py
source/isaaclab_mimic/isaaclab_mimic/envs/pinocchio_envs/nutpour_gr1t2_mimic_env_cfg.py
source/isaaclab_mimic/isaaclab_mimic/envs/pinocchio_envs/pickplace_gr1t2_mimic_env.py
```

這些是快照，不會自動同步回原始工作區。若原始檔案之後又改了，需要重新複製或重新產生此 repo。
