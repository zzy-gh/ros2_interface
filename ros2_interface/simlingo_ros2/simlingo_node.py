"""
SimLingo 原生 ROS2 推理节点。

与 carla_ros2_bench/inference_client_simlingo.py 逻辑完全一致，
仅将 roslibpy (WebSocket) 替换为原生 rclpy API。

使用 --network host 启动容器后，可直接与主机 ROS2 环境通信，无需 WebSocket 中间层。

订阅 (来自 A 机 carla_ros_bridge):
    /carla/hero/rgb_0/image          sensor_msgs/Image
    /carla/hero/imu                  sensor_msgs/Imu
    /carla/hero/gps                  sensor_msgs/NavSatFix
    /carla/hero/speed                std_msgs/Float32
    /carla/hero/global_plan_gnss     carla_msgs/CarlaGnssRoute

发布 (发回 A 机):
    /carla/hero/vehicle_control_cmd  carla_msgs/CarlaEgoVehicleControl
        !! header.stamp 必须复制自最新收到的 image.header.stamp !!

环境变量:
    CKPT_PATH     simlingo checkpoint 路径 (必填)
    VEHICLE_ROLE  CARLA 车辆角色名, 默认 hero
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import hydra
from omegaconf import OmegaConf
from PIL import Image
from filterpy.kalman import MerweScaledSigmaPoints
from filterpy.kalman import UnscentedKalmanFilter as UKF
from scipy.interpolate import PchipInterpolator
from transformers import AutoConfig, AutoProcessor

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from builtin_interfaces.msg import Time
from cv_bridge import CvBridge

from sensor_msgs.msg import Image as ImageMsg, Imu, NavSatFix
from std_msgs.msg import Float32, String
from nav_msgs.msg import Path as NavPath
from geometry_msgs.msg import PoseStamped
from carla_msgs.msg import CarlaEgoVehicleControl, CarlaGnssRoute

# ---------- simlingo imports -------------------------------------------------
# PYTHONPATH 需包含 simlingo repo 根目录
import team_code.transfuser_utils as t_u
from team_code.config_simlingo import GlobalConfig
from team_code.nav_planner import RoutePlanner, LateralPIDController
from team_code.simlingo_utils import get_camera_extrinsics, get_camera_intrinsics
from simlingo_training.utils.custom_types import DrivingInput, LanguageLabel
from simlingo_training.utils.internvl2_utils import build_transform, dynamic_preprocess

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# ---------- QoS --------------------------------------------------------------
SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)


# =============================================================================
# UKF 辅助函数 (与 inference_client_simlingo.py 完全一致)
# =============================================================================

def bicycle_model_forward(x, dt, steer, throttle, brake):
    front_wb    = -0.090769015
    rear_wb     =  1.4178275
    steer_gain  =  0.36848336
    brake_accel = -4.952399
    throt_accel =  0.5633837
    locs_0, locs_1, yaw, speed = x[0], x[1], x[2], x[3]
    accel = brake_accel if brake else throt_accel * throttle
    wheel = steer_gain * steer
    beta  = math.atan(rear_wb / (front_wb + rear_wb) * math.tan(wheel))
    next_x     = locs_0.item() + speed * math.cos(yaw + beta) * dt
    next_y     = locs_1.item() + speed * math.sin(yaw + beta) * dt
    next_yaw   = yaw + speed / rear_wb * math.sin(beta) * dt
    next_speed = max(speed + accel * dt, 0.0)
    return np.array([next_x, next_y, next_yaw, next_speed])

def measurement_function_hx(x):
    return x

def state_mean(state, wm):
    x = np.zeros(4)
    x[0] = np.dot(state[:, 0], wm)
    x[1] = np.dot(state[:, 1], wm)
    x[2] = math.atan2(np.dot(np.sin(state[:, 2]), wm),
                      np.dot(np.cos(state[:, 2]), wm))
    x[3] = np.dot(state[:, 3], wm)
    return x

def measurement_mean(state, wm):
    return state_mean(state, wm)

def residual_state_x(a, b):
    y = a - b; y[2] = t_u.normalize_angle(y[2]); return y

def residual_measurement_h(a, b):
    y = a - b; y[2] = t_u.normalize_angle(y[2]); return y


# =============================================================================
# 辅助: IMU quaternion → compass (与 inference_client_simlingo.py 一致)
# =============================================================================

def imu_to_compass(imu_msg: Imu) -> float:
    """
    ROS2 sensor_msgs/Imu 四元数 → simlingo compass (rad).
    carla_ros_bridge 对 yaw 取了反，这里补回来再经 preprocess_compass。
    """
    q = imu_msg.orientation
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    yaw = -yaw   # carla_ros_bridge 对 yaw 取反，补回来
    return t_u.preprocess_compass(yaw)


# =============================================================================
# SimLingoNode
# =============================================================================

class SimLingoNode(Node):
    """
    原生 ROS2 节点，逻辑完全对应 inference_client_simlingo.py:SimlingoROSClient。
    订阅/发布 topic 名称与原版完全一致。
    """

    def __init__(self):
        super().__init__('simlingo_node')

        # ── 参数 ────────────────────────────────────────────────────────────
        ckpt_path   = os.environ.get('CKPT_PATH', '')
        vehicle_role = os.environ.get('VEHICLE_ROLE', 'hero')

        if not ckpt_path:
            self.get_logger().fatal('环境变量 CKPT_PATH 未设置')
            raise SystemExit(1)

        # ── SimLingo 配置 + 模型 ────────────────────────────────────────────
        self.config = GlobalConfig()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.step   = -1

        self.get_logger().info(f'加载模型: {ckpt_path}')
        self._load_model(ckpt_path)
        self.get_logger().info('模型加载完成')

        # ── 控制器 ──────────────────────────────────────────────────────────
        self.speed_controller = t_u.PIDController(
            k_p=self.config.speed_kp, k_i=self.config.speed_ki,
            k_d=self.config.speed_kd, n=self.config.speed_n,
        )
        self.turn_controller = LateralPIDController(inference_mode=False)

        # ── UKF ─────────────────────────────────────────────────────────────
        self.points = MerweScaledSigmaPoints(
            n=4, alpha=1e-5, beta=2, kappa=0, subtract=residual_state_x
        )
        self.ukf = UKF(
            dim_x=4, dim_z=4,
            fx=bicycle_model_forward,
            hx=measurement_function_hx,
            dt=self.config.carla_frame_rate,
            points=self.points,
            x_mean_fn=state_mean, z_mean_fn=measurement_mean,
            residual_x=residual_state_x, residual_z=residual_measurement_h,
        )
        self.ukf.P = np.diag([0.5, 0.5, 1e-6, 1e-6])
        self.ukf.R = np.diag([0.5, 0.5, 1e-15, 1e-15])
        self.ukf.Q = np.diag([1e-4, 1e-4, 1e-3, 1e-3])
        self.filter_initialized = False

        # ── simlingo 内部状态 ────────────────────────────────────────────────
        self.commands          = deque([4, 4], maxlen=2)
        self.target_point_prev = np.array([1e5, 1e5, 1e5])
        self.image_buffer      = deque(maxlen=1)
        self.last_command      = -1
        self.last_command_tmp  = -1
        self.stuck_detector    = 0
        self.force_move        = 0
        self.T                 = 1
        self.DrivingInput: dict = {}

        # 上一帧控制量（供 UKF predict 使用）
        class _Ctrl:
            steer = throttle = brake = 0.0
        self.control = _Ctrl()

        # ── ROS 传感器缓冲 (与 inference_client 的 _latest 结构一致) ────────
        self._lock = threading.Lock()
        self._latest: dict = {
            'image': None,   # np.ndarray  BGR  H×W×3
            'stamp': None,   # builtin_interfaces/Time (来自 image header)
            'imu':   None,   # sensor_msgs/Imu
            'gps':   None,   # np.ndarray [lat, lon, alt]
            'speed': None,   # float  m/s
        }
        self._route_set    = False
        self._route_planner: RoutePlanner | None = None
        self.lat_ref = self.lon_ref = 0.0

        self._bridge = CvBridge()

        # ── 订阅 ────────────────────────────────────────────────────────────
        r = vehicle_role
        self.create_subscription(
            ImageMsg, f'/carla/{r}/rgb_0/image', self._on_image, SENSOR_QOS)
        self.create_subscription(
            Imu, f'/carla/{r}/imu', self._on_imu, SENSOR_QOS)
        self.create_subscription(
            NavSatFix, f'/carla/{r}/gps', self._on_gps, SENSOR_QOS)
        self.create_subscription(
            Float32, f'/carla/{r}/speed', self._on_speed, SENSOR_QOS)
        self.create_subscription(
            CarlaGnssRoute, f'/carla/{r}/global_plan_gnss',
            self._on_route_gnss, 10)

        # ── 发布 ────────────────────────────────────────────────────────────
        self._ctrl_pub = self.create_publisher(
            CarlaEgoVehicleControl, f'/carla/{r}/vehicle_control_cmd', 1)

        # 调试用可视化（可选）
        self._wp_pub   = self.create_publisher(NavPath,  '/simlingo/pred_waypoints',  1)
        self._lang_pub = self.create_publisher(String,   '/simlingo/language_output', 1)

        # ── 定时器：与相机频率对齐，触发推理 ──────────────────────────────
        # 20 Hz 的仿真中，每帧 50ms；推理比较重，用 50ms 定时器即可
        self.create_timer(1.0 / self.config.carla_fps, self._run_once)

        self.get_logger().info(
            f'SimLingoNode 就绪 | 车辆角色={r} | 设备={self.device} | '
            f'等待第一帧传感器数据 + global_plan ...'
        )

    # =========================================================================
    # 模型加载  (与 inference_client_simlingo.py 完全一致)
    # =========================================================================

    def _load_model(self, ckpt_path: str):
        cfg_path = Path(ckpt_path).parent.parent.parent / '.hydra' / 'config.yaml'
        self.cfg = OmegaConf.load(cfg_path)
        self.cfg.model.vision_model.use_global_img = self.cfg.data_module.use_global_img

        processor = AutoProcessor.from_pretrained(
            self.cfg.model.vision_model.variant, trust_remote_code=True)
        self.tokenizer = (
            processor.tokenizer if 'tokenizer' in processor.__dict__ else processor)
        self.tokenizer.add_special_tokens({'additional_special_tokens': [
            '<WAYPOINTS>', '<WAYPOINTS_DIFF>', '<ORG_WAYPOINTS_DIFF>',
            '<ORG_WAYPOINTS>', '<WAYPOINT_LAST>', '<ROUTE>', '<ROUTE_DIFF>',
            '<TARGET_POINT>',
        ]})
        self.tokenizer.padding_side = 'left'

        cache_dir = f"pretrained/{self.cfg.model.vision_model.variant.split('/')[1]}"
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        self.model = hydra.utils.instantiate(
            self.cfg.model,
            cfg_data_module=self.cfg.data_module,
            processor=processor,
            cache_dir=cache_dir,
            _recursive_=False,
        ).to(self.device)
        torch.set_default_dtype(default_dtype)

        weights_path = Path(ckpt_path)
        if weights_path.is_dir():
            weights_path = weights_path / 'pytorch_model.pt'
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()

        if self.config.eval_route_as == -1:
            self.config.eval_route_as = self.model.route_as

        # InternVL2 图像变换
        self._img_transform = build_transform(input_size=448)

        # 预加载 InternVL2 对话模块 + 计算 image token 数量
        self._load_conv_module(cache_dir)
        tmp_cfg = AutoConfig.from_pretrained(
            self.cfg.model.vision_model.variant, trust_remote_code=True)
        img_size   = tmp_cfg.force_image_size or tmp_cfg.vision_config.image_size
        patch_size = tmp_cfg.vision_config.patch_size
        self.num_image_token = int(
            (img_size // patch_size) ** 2 * (tmp_cfg.downsample_ratio ** 2))

    def _load_conv_module(self, cache_dir: str):
        model_path = os.path.join(cache_dir, 'conversation.py')
        if not os.path.exists(model_path):
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id=self.cfg.model.vision_model.variant, local_dir=cache_dir)
        spec = importlib.util.spec_from_file_location('get_conv_template', model_path)
        mod  = importlib.util.module_from_spec(spec)
        sys.modules['get_conv_template'] = mod
        spec.loader.exec_module(mod)
        self._conv_module = mod

    # =========================================================================
    # 传感器回调  (原版用 dict 访问，这里用 ROS2 消息属性访问)
    # =========================================================================

    def _on_image(self, msg: ImageMsg):
        """对应 inference_client 的 _on_image，用 CvBridge 替代 base64 解码。"""
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'图像解码失败: {e}')
            return
        with self._lock:
            self._latest['image'] = bgr
            self._latest['stamp'] = msg.header.stamp   # 直接是 builtin_interfaces/Time

    def _on_imu(self, msg: Imu):
        with self._lock:
            self._latest['imu'] = msg

    def _on_gps(self, msg: NavSatFix):
        """对应 inference_client 的 _on_gps: [lat, lon, alt]。"""
        with self._lock:
            self._latest['gps'] = np.array([msg.latitude, msg.longitude, msg.altitude])

    def _on_speed(self, msg: Float32):
        with self._lock:
            self._latest['speed'] = float(msg.data)

    def _on_route_gnss(self, msg: CarlaGnssRoute):
        """
        对应 inference_client 的 _on_route_gnss。
        carla_msgs/CarlaGnssRoute 转为 simlingo 的 global_plan_gps 格式，
        只处理一次。
        """
        if self._route_set:
            return

        coords  = msg.coordinates   # list of sensor_msgs/NavSatFix
        options = msg.road_options  # list of int (RoadOption enum value)

        if not coords or not options:
            return

        global_plan_gps = []
        for c, o in zip(coords, options):
            global_plan_gps.append((
                {'lat': c.latitude, 'lon': c.longitude, 'z': c.altitude},
                o,
            ))

        self.lat_ref = coords[0].latitude
        self.lon_ref = coords[0].longitude
        self._route_planner = RoutePlanner(
            min_distance=self.config.route_planner_min_distance,
            max_distance=self.config.route_planner_max_distance,
            lat_ref=self.lat_ref,
            lon_ref=self.lon_ref,
        )
        self._route_planner.set_route(global_plan_gps, gps=True)
        self._route_set = True
        self.get_logger().info(
            f'路径加载完成 ({len(coords)} 个点), '
            f'lat_ref={self.lat_ref:.6f}, lon_ref={self.lon_ref:.6f}'
        )

    # =========================================================================
    # tick  (与 inference_client_simlingo.py:tick 完全一致，仅消息类型不同)
    # =========================================================================

    @torch.inference_mode()
    def _tick(self, image_bgr: np.ndarray, imu_msg: Imu,
              gps: np.ndarray, speed: float) -> float:
        # ---- 图像预处理 (jpeg roundtrip + 裁剪 + InternVL2) ----------------
        _, buf   = cv2.imencode('.jpg', image_bgr)
        camera   = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        rgb_pos  = cv2.cvtColor(camera, cv2.COLOR_BGR2RGB)
        rgb_pos  = rgb_pos[:int(rgb_pos.shape[0] - (rgb_pos.shape[0] * 4.8) // 16), :, :]
        rgb_pos  = np.transpose(rgb_pos, (2, 0, 1))
        rgb      = np.array([rgb_pos])
        self.image_buffer.append(rgb)

        _, C, H, W = rgb.shape
        image_pil   = Image.fromarray(rgb.squeeze(0).transpose(1, 2, 0))
        images      = dynamic_preprocess(
            image_pil, image_size=448,
            use_thumbnail=self.cfg.model.vision_model.use_global_img,
            max_num=2,
        )
        pixel_values = torch.stack([self._img_transform(im) for im in images])
        processed    = pixel_values.unsqueeze(0)   # (1, P, C, h, w)
        num_patches, h, w = processed.shape[1], processed.shape[3], processed.shape[4]
        processed    = processed.view(1, self.T, num_patches, C, h, w)

        # ---- GPS → CARLA 坐标 + UKF ----------------------------------------
        gps_pos = self._route_planner.convert_gps_to_carla(gps)
        compass = imu_to_compass(imu_msg)   # 使用上面定义的函数，处理了 yaw 取反

        if not self.filter_initialized:
            self.ukf.x = np.array([gps_pos[0], gps_pos[1],
                                   t_u.normalize_angle(compass), speed])
            self.filter_initialized = True
        self.ukf.predict(
            steer=self.control.steer,
            throttle=self.control.throttle,
            brake=self.control.brake,
        )
        self.ukf.update(np.array([gps_pos[0], gps_pos[1],
                                  t_u.normalize_angle(compass), speed]))
        gps_filtered = self.ukf.x[0:2]

        # ---- 路径规划 → target_point ----------------------------------------
        wp_route = self._route_planner.run_step(np.append(gps_filtered, gps_pos[2]))
        if len(wp_route) > 2:
            target_point,      far_command = wp_route[1]
            next_target_point, _           = wp_route[2]
        elif len(wp_route) > 1:
            target_point,      far_command = wp_route[1]
            next_target_point, _           = wp_route[1]
        else:
            target_point,      far_command = wp_route[0]
            next_target_point, _           = wp_route[0]

        if self.last_command_tmp != far_command:
            self.last_command = self.last_command_tmp
        self.last_command_tmp = far_command
        if (np.asarray(target_point) != self.target_point_prev).all():
            self.target_point_prev = np.asarray(target_point)
            self.commands.append(getattr(far_command, 'value', far_command))

        ego_tp      = t_u.inverse_conversion_2d(target_point[:2],      gps_filtered, compass)
        ego_tp_next = t_u.inverse_conversion_2d(next_target_point[:2], gps_filtered, compass)
        target_pt_t = torch.from_numpy(ego_tp[np.newaxis]).to(
            self.device, dtype=torch.float32)

        # ---- 构建文字提示 + tokenize ----------------------------------------
        speed_rounded = round(speed, 1)
        prompt_ll     = self._build_language_label(speed_rounded, ego_tp, ego_tp_next)

        # ---- 相机内/外参 -----------------------------------------------------
        cam_intr = (get_camera_intrinsics(W, H, self.config.camera_fov_0)
                    .unsqueeze(0).view(1, 3, 3).float().to(self.device))
        cam_extr = (get_camera_extrinsics()
                    .unsqueeze(0).view(1, 4, 4).float().to(self.device))

        # ---- 填充 DrivingInput (与 inference_client 一致，补全所有字段) ------
        self.DrivingInput = {
            'camera_images':     processed.to(self.device, dtype=torch.bfloat16),
            'image_sizes':       None,
            'camera_intrinsics': cam_intr,
            'camera_extrinsics': cam_extr,
            'vehicle_speed':     torch.FloatTensor([speed_rounded]).unsqueeze(0).to(self.device),
            'target_point':      target_pt_t,
            'prompt':            prompt_ll,
            'prompt_inference':  prompt_ll,
        }
        return speed

    # =========================================================================
    # 文字提示构建 (对应 agent_simlingo.py 的 tick 末段)
    # =========================================================================

    def _build_language_label(self, speed: float,
                              ego_tp: np.ndarray,
                              ego_tp_next: np.ndarray) -> LanguageLabel:
        # 构造 target_point placeholder
        target_points_np = np.array([ego_tp, ego_tp_next])
        placeholder_values = {'<TARGET_POINT>': target_points_np}
        tmp = {
            self.tokenizer.convert_tokens_to_ids(k): v
            for k, v in placeholder_values.items()
        }

        prompt_tp = 'Target waypoint: <TARGET_POINT><TARGET_POINT>.'
        if self.config.use_cot:
            prompt = f'Current speed: {speed} m/s. {prompt_tp} What should the ego do next?'
        else:
            prompt = f'Current speed: {speed} m/s. {prompt_tp} Predict the waypoints.'

        # InternVL2 chat template
        question = f'<image>\n{prompt}'
        template = self._conv_module.get_conv_template('internlm2-chat')
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        sys_msg = (template.system_template.replace(
            '{system_message}', template.system_message) + template.sep)
        query = query.replace(sys_msg, '')

        # 插入 image tokens
        num_patches_all = 2
        image_tokens = ('<img>'
                        + '<IMG_CONTEXT>' * self.num_image_token * num_patches_all
                        + '</img>')
        query = query.replace('<image>', image_tokens, 1)

        tokenized = self.tokenizer(
            [query], padding=True, return_tensors='pt',
            return_offsets_mapping=True, add_special_tokens=False,
        )
        ids   = tokenized['input_ids']
        valid = ids != self.tokenizer.pad_token_id

        return LanguageLabel(
            phrase_ids=ids.to(self.device),
            phrase_valid=valid.to(self.device),
            phrase_mask=valid.to(self.device),
            placeholder_values=[tmp],
            language_string=[query],
            loss_masking=None,
        )

    # =========================================================================
    # control_pid  (与 inference_client_simlingo.py 完全一致)
    # =========================================================================

    def _control_pid(self, pred_route, velocity: float, pred_speed_wps):
        route_waypoints = pred_route[0].data.cpu().numpy()
        speed           = float(velocity)
        speed_waypoints = pred_speed_wps[0].data.cpu().numpy()

        one_second  = int(self.config.carla_fps
                          // (self.config.wp_dilation * self.config.data_save_freq))
        half_second = one_second // 2
        desired_speed = (np.linalg.norm(
            speed_waypoints[half_second - 2] - speed_waypoints[one_second - 2]) * 2.0)

        brake    = ((desired_speed < self.config.brake_speed)
                    or ((speed / max(desired_speed, 1e-3)) > self.config.brake_ratio))
        delta    = float(np.clip(desired_speed - speed, 0.0, self.config.clip_delta))
        throttle = float(np.clip(self.speed_controller.step(delta),
                                 0.0, self.config.clip_throttle))
        if brake:
            throttle = 0.0

        # interpolate_waypoints (与 agent_simlingo 完全一致，inline)
        wp    = route_waypoints.copy()
        wp    = np.concatenate((np.zeros_like(wp[:1]), wp))
        shift = np.roll(wp, 1, axis=0); shift[0] = shift[1]
        d     = np.linalg.norm(wp - shift, axis=1); d = np.cumsum(d)
        d    += np.arange(len(d)) * 1e-4
        interp_fn   = PchipInterpolator(d, wp, axis=0)
        x_arr       = np.arange(0.1, d[-1], 0.1)
        route_interp = interp_fn(x_arr) if len(x_arr) else wp[None, -1]

        steer = self.turn_controller.step(route_interp, speed)
        steer = float(np.clip(steer, -1.0, 1.0))
        return round(steer, 3), throttle, bool(brake)

    # =========================================================================
    # run_once  (与 inference_client_simlingo.py 完全一致，轮询→定时器触发)
    # =========================================================================

    def _run_once(self):
        with self._lock:
            img   = self._latest['image']
            stamp = self._latest['stamp']
            imu   = self._latest['imu']
            gps   = self._latest['gps']
            speed = self._latest['speed']
            self._latest['stamp'] = None   # 消费掉，避免重复发送
        if img is None or stamp is None or imu is None or gps is None or speed is None:
            return
        if not self._route_set:
            return

        self.step += 1

        # 初始帧：制动等待（与 inference_client 一致）
        if self.step < self.config.inital_frames_delay:
            self._publish_control(stamp, 0.0, 0.0, 1.0)
            return

        # tick → 推理 → 控制
        current_speed = self._tick(img, imu, gps, speed)

        model_input = DrivingInput(**self.DrivingInput)
        with torch.inference_mode():
            pred_speed_wps, pred_route, language = self.model(model_input)

        steer, throttle, brake = self._control_pid(
            pred_route.float()     if pred_route     is not None else None,
            current_speed,
            pred_speed_wps.float() if pred_speed_wps is not None else None,
        )

        # 卡死检测 / 蠕行 (与 inference_client 一致)
        if current_speed < 0.1:
            self.stuck_detector += 1
        else:
            self.stuck_detector = 0
        if self.stuck_detector > self.config.stuck_threshold:
            self.force_move = self.config.creep_duration
        if self.force_move > 0:
            throttle = max(self.config.creep_throttle, throttle)
            brake    = False
            self.force_move -= 1

        self.control.steer    = float(steer)
        self.control.throttle = float(throttle)
        self.control.brake    = float(brake)

        self._publish_control(stamp, steer, throttle, brake)

        # 可选：发布路径点 + 语言输出供可视化/调试
        if pred_route is not None:
            self._publish_waypoints(pred_route[0].cpu().numpy(), stamp)
        if language:
            msg = String()
            msg.data = language[0] if isinstance(language, list) else str(language)
            self._lang_pub.publish(msg)

    # =========================================================================
    # 发布控制  (timestamp 必须复制自 image header — Bench2Drive 要求)
    # =========================================================================

    def _publish_control(self, stamp: Time,
                         steer: float, throttle: float, brake: float):
        ctrl = CarlaEgoVehicleControl()
        ctrl.header.stamp    = stamp          # !! 必须从 image stamp 复制 !!
        ctrl.header.frame_id = 'ego_vehicle'
        ctrl.steer           = float(steer)
        ctrl.throttle        = float(throttle)
        ctrl.brake           = float(brake)
        ctrl.hand_brake      = False
        ctrl.reverse         = False
        ctrl.gear            = 1
        ctrl.manual_gear_shift = False
        self._ctrl_pub.publish(ctrl)

    def _publish_waypoints(self, route: np.ndarray, stamp: Time):
        """将 ego 坐标系路径点转换为世界坐标系后发布，供 rviz2 可视化。"""
        path_msg = NavPath()
        path_msg.header.stamp    = stamp
        path_msg.header.frame_id = 'map'
        filtered = self.ukf.x
        cos_h, sin_h = math.cos(filtered[2]), math.sin(filtered[2])
        for wp in route:
            p = PoseStamped()
            p.header = path_msg.header
            p.pose.position.x = filtered[0] + cos_h * wp[0] - sin_h * wp[1]
            p.pose.position.y = filtered[1] + sin_h * wp[0] + cos_h * wp[1]
            path_msg.poses.append(p)
        self._wp_pub.publish(path_msg)


# =============================================================================
def main(args=None):
    rclpy.init(args=args)
    node = SimLingoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
