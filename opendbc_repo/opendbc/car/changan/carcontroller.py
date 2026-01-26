"""CarController for Changan vehicles.

Handles CAN message generation for vehicle control including:
- Lateral control (angle-based steering commands @ 100Hz)
- Longitudinal control (acceleration/deceleration @ 50Hz with dynamic torque mapping)
- HUD updates (cruise speed and status icons @ 10Hz)

Features:
- Dynamic torque mapping based on speed for smooth power delivery
- Slope compensation for uphill/downhill driving
- Stop-and-go functionality with lead vehicle tracking
- Counter synchronization with stock ECU messages
"""

import numpy as np
from opendbc.can.packer import CANPacker
from opendbc.car import Bus, apply_std_steer_angle_limits, structs
from opendbc.car.interfaces import CarControllerBase
from opendbc.car.changan import changancan
from opendbc.car.changan.values import CarControllerParams, CAR
from openpilot.common.conversions import Conversions as CV


class CarController(CarControllerBase):
  def __init__(self, dbc_names, CP):
    super().__init__(dbc_names, CP)
    self.params = CarControllerParams(self.CP)
    self.packer = CANPacker(dbc_names[Bus.pt])
    self.frame = 0
    self.last_angle = 0
    self.last_acctrq = -5000
    self.first_start = True

    # 发送计数器初始化
    self.counter_244 = 0
    self.counter_1ba = 0
    self.counter_17e = 0
    self.counter_307 = 0
    self.counter_31a = 0

    self.last_apply_accel = 0.0
    self.stop_lead_distance = 0.0
    self.last_speed = 0.0

    # 纵向动力学补偿变量
    self.expected_accel = 0.0
    self.actual_accel_filtered = 0.0  # 滤波后的实际加速度
    self.slope_compensation = 0.0      # 动态坡度补偿值

    self.expected_daccel = 0.0
    self.actual_daccel_filtered = 0.0  # 滤波后的实际减速度
    self.slope_daccel = 0.0            # 减速阶段动态补偿值

  def update(self, CC, CS, now_nanos):
    actuators = CC.actuators
    hud_control = CC.hudControl

    # 初始化计数器，从 CarState 获取当前总线值，实现与原车心跳的无缝对接
    if self.first_start:
      self.counter_244 = int(CS.counter_244) & 0xF  # 0x244: ACC 加减速与扭矩控制计数器
      self.counter_1ba = int(CS.counter_1ba) & 0xF  # 0x1BA: 转向角度控制计数器
      self.counter_17e = int(CS.counter_17e) & 0xF  # 0x17E: EPS 控制授权心跳计数器
      self.counter_307 = int(CS.counter_307) & 0xF  # 0x307: 仪表巡航车速同步计数器
      self.counter_31a = int(CS.counter_31a) & 0xF  # 0x31A: 仪表 ADAS 状态及图标计数器
      self.last_angle = CS.out.steeringAngleDeg      # 记录初始角度，作为标准速率限制的起点
      self.first_start = False

    can_sends = []

    # -------------------------------------------------------------------------
    # 1. 横向转向控制逻辑 (Steering Control)
    # -------------------------------------------------------------------------
    self.counter_1ba = (self.counter_1ba + 1) & 0xF
    self.counter_17e = (self.counter_17e + 1) & 0xF

    # 判断转向是否激活（OP 激活且驾驶员未强行压盘）
    lat_active = CC.latActive and not CS.steeringPressed

    if lat_active:
      apply_angle = actuators.steeringAngleDeg + CS.out.steeringAngleOffsetDeg
      # 应用 standard 变化率限制，防止方向盘打得太突兀
      apply_angle = apply_std_steer_angle_limits(
        apply_angle, self.last_angle, CS.out.vEgoRaw, CS.out.steeringAngleDeg,
        lat_active, self.params.ANGLE_LIMITS
      )
      # Carrot 优化：放宽单帧变化限制为 30 度，在大转角弯道更从容
      apply_angle = np.clip(apply_angle, CS.out.steeringAngleDeg - 30, CS.out.steeringAngleDeg + 30)
      # 物理限位防护 (480度)
      apply_angle = np.clip(apply_angle, -self.params.MAX_STEERING_ANGLE, self.params.MAX_STEERING_ANGLE)
    else:
      # 未激活时跟随原车角度偏移，保持静默
      apply_angle = CS.out.steeringAngleDeg

    self.last_angle = apply_angle

    # 【信号 0x1BA】 向底盘发送转向请求和期望角度信号
    if CS.sigs1ba:
      can_sends.append(changancan.create_steering_control(self.packer, CS.sigs1ba, apply_angle, lat_active, self.counter_1ba))

    # 【信号 0x17E】 告诉底盘 EPS 助力系统横向控制是否可用 (心跳信号)
    if CS.sigs17e:
      can_sends.append(changancan.create_eps_control(self.packer, CS.sigs17e, lat_active, self.counter_17e))

    # -------------------------------------------------------------------------
    # 2. 仪表 HUD 状态显示 (ACC HUD)
    # -------------------------------------------------------------------------
    # Lateral-only mode: We still send 0x31A to override dash icons (HWA/IACC status).
    # Forwarding for 0x31A is BLOCKED in safety_changan.h.
    if self.frame % 10 == 0:
      self.counter_31a = (self.counter_31a + 1) & 0xF
      if CS.sigs31a:
        # Use IACC mode 3 (Green) when active, 0 when inactive.
        # HWA mode 2 (Blue) is fixed in changancan.py based on enabled state.
        can_sends.append(changancan.create_acc_hud(self.packer, CS.sigs31a, self.counter_31a, lat_active, CS.steeringPressed))

    # ACC control (0x244) and speed sync (0x307) remain forwarded for now.

    # 更新执行器状态回执
    new_actuators = actuators.as_builder()
    new_actuators.steeringAngleDeg = float(self.last_angle)
    new_actuators.accel = float(self.last_apply_accel)

    self.frame += 1
    return new_actuators, can_sends
