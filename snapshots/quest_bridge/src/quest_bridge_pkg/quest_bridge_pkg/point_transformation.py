import numpy as np
from scipy.spatial.transform import Rotation as R

class IncrementalTeleoperation:
    """
    增量遙控操作同步類
    實現手把(Hand)與機械臂(Arm)的鏡像同步
    
    邏輯：
    1. 位移同步：計算手把當前位置與起始位置的增量，直接加在機械臂起始位置上
    2. 旋轉同步：計算手把當前姿態相對於起始姿態的增量，應用在機械臂起始姿態上
    
    這樣可以確保當手把原地旋轉時，機械臂末端也原地旋轉，而不會位移
    """
    
    def __init__(self):
        """初始化起始位姿"""
        # Hand (遙控手把) 的起始位姿
        self.hand_start_pos = None
        self.hand_start_rot = None
        
        # Arm (機械臂) 的起始位姿
        self.arm_start_pos = None
        self.arm_start_rot = None
        
        # Hand 到 Arm 的座標系轉換（用於不同座標系的設備）
        self.hand2arm_transform_pos = np.array([0.0, 0.0, 0.0])  # 位置偏移
        self.hand2arm_transform_rot = R.from_quat([0, 0, 0, 1])  # 旋轉（無旋轉）
    
    def set_start_poses(self, hand_start_pos, hand_start_quat, arm_start_pos, arm_start_quat):
        """
        設定 Hand 和 Arm 的起始位姿（基準點）
        
        Args:
            hand_start_pos: list/array, Hand 的起始位置 [x, y, z]
            hand_start_quat: list/array, Hand 的起始四元數 [qx, qy, qz, qw]
            arm_start_pos: list/array, Arm 的起始位置 [x, y, z]
            arm_start_quat: list/array, Arm 的起始四元數 [qx, qy, qz, qw]
        
        Returns:
            無(直接存儲在類別變數中，並 print 起始位姿)
        """
        # 轉換為 numpy 陣列並創建 Rotation 物件
        self.hand_start_pos = np.array(hand_start_pos, dtype=float)
        self.hand_start_rot = R.from_quat(hand_start_quat)
        
        self.arm_start_pos = np.array(arm_start_pos, dtype=float)
        self.arm_start_rot = R.from_quat(arm_start_quat)
        
        # 打印起始位姿
        print("=" * 60)
        print("設定起始位姿 - 增量遙控操作基準點")
        print("=" * 60)
        print("\n【Hand (遙控手把) 起始位姿】")
        print(f"位置: [{self.hand_start_pos[0]:.4f}, {self.hand_start_pos[1]:.4f}, {self.hand_start_pos[2]:.4f}]")
        hand_start_quat_norm = self.hand_start_rot.as_quat()
        print(f"四元數: [{hand_start_quat_norm[0]:.4f}, {hand_start_quat_norm[1]:.4f}, {hand_start_quat_norm[2]:.4f}, {hand_start_quat_norm[3]:.4f}]")
        
        print("\n【Arm (機械臂) 起始位姿】")
        print(f"位置: [{self.arm_start_pos[0]:.4f}, {self.arm_start_pos[1]:.4f}, {self.arm_start_pos[2]:.4f}]")
        arm_start_quat_norm = self.arm_start_rot.as_quat()
        print(f"四元數: [{arm_start_quat_norm[0]:.4f}, {arm_start_quat_norm[1]:.4f}, {arm_start_quat_norm[2]:.4f}, {arm_start_quat_norm[3]:.4f}]")
        print("=" * 60)
        print()
    
    def set_hand2arm_transform(self, transform_pos, transform_quat):
        """
        設定 Hand 到 Arm 的座標系轉換（當兩個設備的座標系不同時使用）
        
        Args:
            transform_pos: list/array, Hand 座標系原點在 Arm 座標系中的位置 [x, y, z]
            transform_quat: list/array, Hand 座標系到 Arm 座標系的旋轉四元數 [qx, qy, qz, qw]
        
        Returns:
            無(直接存儲在類別變數中)
        """
        self.hand2arm_transform_pos = np.array(transform_pos, dtype=float)
        self.hand2arm_transform_rot = R.from_quat(transform_quat)
        
        print("=" * 60)
        print("設定 Hand 到 Arm 的座標系轉換")
        print("=" * 60)
        print(f"位置偏移: [{self.hand2arm_transform_pos[0]:.4f}, {self.hand2arm_transform_pos[1]:.4f}, {self.hand2arm_transform_pos[2]:.4f}]")
        transform_quat_norm = self.hand2arm_transform_rot.as_quat()
        print(f"旋轉四元數: [{transform_quat_norm[0]:.4f}, {transform_quat_norm[1]:.4f}, {transform_quat_norm[2]:.4f}, {transform_quat_norm[3]:.4f}]")
        print("=" * 60)
        print()
    
    def sync_teleoperation(self, hand_current_pos, hand_current_quat):
        """
        根據 Hand 的當前位姿計算 Arm 的目標位姿
        
        Args:
            hand_current_pos: list/array, Hand 的當前位置 [x, y, z]
            hand_current_quat: list/array, Hand 的當前四元數 [qx, qy, qz, qw]
        
        Returns:
            dict: 包含以下內容
                - 'arm_pos': Arm 的目標位置
                - 'arm_quat': Arm 的目標四元數
                - 'displacement': Hand 的位移增量
                - 'delta_rot': Hand 的旋轉增量（Rotation 物件）
        """
        if self.hand_start_pos is None or self.arm_start_pos is None:
            raise ValueError("請先呼叫 set_start_poses() 來設定起始位姿")
        
        hand_current_pos = np.array(hand_current_pos, dtype=float)
        hand_current_rot = R.from_quat(hand_current_quat)
        
        # 1. 計算 Hand 的位移增量（在 Hand 座標系中）
        displacement_hand = hand_current_pos - self.hand_start_pos
        
        # 2. 計算 Hand 的旋轉增量
        delta_rot = hand_current_rot * self.hand_start_rot.inv()
        
        # 3. 將 Hand 座標系的位移轉換到 Arm 座標系
        # 使用 Hand->Arm 轉換矩陣的旋轉部分來轉換位移向量
        displacement_arm = self.hand2arm_transform_rot.apply(displacement_hand)
        
        # 4. 應用增量到 Arm
        # Arm 目標位置 = Arm 起始位置 + 轉換後的位移
        arm_target_pos = self.arm_start_pos + displacement_arm
        
        # Arm 目標姿態
        delta_rot_arm = self.hand2arm_transform_rot * delta_rot * self.hand2arm_transform_rot.inv()
        arm_target_rot = delta_rot_arm * self.arm_start_rot
        
        result = {
            'arm_pos': arm_target_pos,
            'arm_quat': arm_target_rot.as_quat(),
            'displacement_hand': displacement_hand,  # Hand 座標系中的位移
            'displacement_arm': displacement_arm,    # 轉換到 Arm 座標系後的位移
            'delta_rot': delta_rot,
            'hand_current_pos': hand_current_pos,
            'hand_current_rot': hand_current_rot
        }
        
        return result
    