from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from controller import Robot

try:
    import cv2
except Exception:
    cv2 = None

try:
    import torch
except Exception:
    torch = None

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


class C:
    CAMERA = "cam"
    LIDAR = "lidar"
    REAR_SONAR = "us_rear"
    FRONT_SONAR = "us_front"
    FRONT_PSD = "psd_front"
    MOTORS = ("wheel_fl_motor", "wheel_fr_motor", "wheel_bl_motor", "wheel_br_motor")
    LEFT = ("wheel_fl_motor", "wheel_bl_motor")
    RIGHT = ("wheel_fr_motor", "wheel_br_motor")
    ENCODERS = ("wheel_fl_sensor", "wheel_fr_sensor", "wheel_bl_sensor", "wheel_br_sensor")
    WHEEL_RADIUS = 0.065
    TRACK = 0.306
    WHEEL_LIMIT = 8.7
    WHEEL_SLEW = 10.0
    MAX_V = 0.23
    SEARCH_V = 0.13
    APPROACH_V = 0.15
    CLOSE_V = 0.075
    MAX_W = 1.35
    ROBOT_RADIUS = 0.285
    SAFETY_MARGIN = 0.125
    FRONT_STOP = 0.52
    FRONT_SLOW = 0.92
    REAR_MIN = 0.75
    LIDAR_MIN = 0.05
    LIDAR_PLAN_RANGE = 3.2
    PLAN_PERIOD = 0.10
    PLAN_HORIZON = 1.15
    PLAN_DT = 0.10
    CAMERA_PERIOD = 0.12
    FRUIT_PERIOD = 0.35
    FLAG_PERIOD = 0.55
    GROUND_PERIOD = 0.16
    FRUIT_CONF = 0.36
    FLAG_CONF = 0.38
    FRUIT_SIZE = {"apple": 0.080, "orange": 0.090}
    TARGET_CONFIRM = 2
    TARGET_LOST = 0.70
    FLAG_LOST = 0.90
    FRUIT_CLOSE_DIST = 0.33
    FRUIT_CLOSE_AREA = 0.018
    SCOOP_DURATION = 0.95
    PICKUP_VERIFY_DURATION = 0.50
    PICKUP_RETRIES = 2
    FLAG_CLOSE_AREA = 0.050
    PILE_ON_DWELL = 0.65
    REVERSE_DURATION = 1.35
    EXIT_TURN_DURATION = 0.85
    BLOCKED_RECOVERY_DELAY = 1.85
    RECOVERY_REVERSE_DURATION = 1.15
    RECOVERY_TURN_DURATION = 1.05
    DASHBOARD = True


@dataclass
class Detection:
    label: str
    kind: str
    confidence: float
    box: tuple[int, int, int, int]
    cx: float
    cy: float
    area: float
    bearing: float
    distance: float | None = None


@dataclass
class Plan:
    v: float
    w: float
    mode: str
    clearance: float
    peer_distance: float


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def normalized(text: object) -> str:
    return "_".join(str(text).strip().lower().replace("-", "_").replace("/", "_").split())


def label_type(label: str) -> str | None:
    value = normalized(label)
    if "apple" in value:
        return "apple"
    if "orange" in value:
        return "orange"
    return None


def stable_fraction(name: str) -> float:
    h = hashlib.sha256(name.encode("utf-8")).hexdigest()
    return int(h[:10], 16) / float(16 ** 10 - 1)


def tensor_array(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


class TemporalTarget:
    def __init__(self, confirmations: int, timeout: float):
        self.confirmations = confirmations
        self.timeout = timeout
        self.target: Detection | None = None
        self.pending: Detection | None = None
        self.hits = 0
        self.last_seen = -1e9

    def clear(self) -> None:
        self.target = None
        self.pending = None
        self.hits = 0
        self.last_seen = -1e9

    def fresh(self, t: float) -> Detection | None:
        if self.target is not None and t - self.last_seen <= self.timeout:
            return self.target
        return None

    def update(self, candidates: list[Detection], t: float, score) -> Detection | None:
        if self.target is not None and t - self.last_seen > self.timeout:
            self.target = None
        candidate = min(candidates, key=score) if candidates else None
        if candidate is None:
            return self.fresh(t)
        if self.target is not None and self._same(self.target, candidate):
            self.target = self._blend(self.target, candidate)
            self.last_seen = t
            self.pending = None
            self.hits = 0
            return self.target
        if self.pending is not None and self._same(self.pending, candidate):
            self.pending = self._blend(self.pending, candidate)
            self.hits += 1
        else:
            self.pending = candidate
            self.hits = 1
        if self.target is None and self.hits >= self.confirmations:
            self.target = self.pending
            self.last_seen = t
            self.pending = None
            self.hits = 0
        return self.fresh(t)

    @staticmethod
    def _same(a: Detection, b: Detection) -> bool:
        if a.kind != b.kind:
            return False
        if abs(a.cx - b.cx) > 0.28 or abs(a.cy - b.cy) > 0.32:
            return False
        ax0, ay0, ax1, ay1 = a.box
        bx0, by0, bx1, by1 = b.box
        ix0, iy0 = max(ax0, bx0), max(ay0, by0)
        ix1, iy1 = min(ax1, bx1), min(ay1, by1)
        inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        aa = max(1, ax1 - ax0) * max(1, ay1 - ay0)
        ab = max(1, bx1 - bx0) * max(1, by1 - by0)
        return inter / max(1.0, aa + ab - inter) > 0.05

    @staticmethod
    def _blend(a: Detection, b: Detection) -> Detection:
        q = 0.68
        d = b.distance
        if a.distance is not None and b.distance is not None:
            d = q * b.distance + (1.0 - q) * a.distance
        return Detection(
            b.label,
            b.kind,
            q * b.confidence + (1.0 - q) * a.confidence,
            b.box,
            q * b.cx + (1.0 - q) * a.cx,
            q * b.cy + (1.0 - q) * a.cy,
            q * b.area + (1.0 - q) * a.area,
            q * b.bearing + (1.0 - q) * a.bearing,
            d,
        )


class Model:
    def __init__(self, name: str, path: Path, conf: float, fov: float, width: int, imgsz: int):
        self.name = name
        self.path = path
        self.conf = conf
        self.fov = fov
        self.width = width
        self.imgsz = imgsz
        self.model = None
        self.names: dict[int, str] = {}
        self.error = ""

    def load(self) -> bool:
        if YOLO is None:
            self.error = "ultralytics_not_installed"
            print(f"[{self.name}] error={self.error}", flush=True)
            return False
        if not self.path.is_file():
            self.error = f"missing_model={self.path}"
            print(f"[{self.name}] error={self.error}", flush=True)
            return False
        try:
            self.model = YOLO(str(self.path))
            raw = getattr(self.model, "names", {})
            self.names = self._names(raw)
            print(f"[{self.name}] loaded=True classes={self.names}", flush=True)
            return True
        except Exception as exc:
            self.error = repr(exc)
            print(f"[{self.name}] error={self.error}", flush=True)
            return False

    def infer(self, frame: np.ndarray) -> list[Detection] | None:
        if self.model is None:
            return None
        try:
            result = self.model.predict(source=frame, conf=self.conf, imgsz=self.imgsz, device="cpu", verbose=False, max_det=30)[0]
            raw_names = self._names(getattr(result, "names", {}))
            if raw_names:
                self.names = raw_names
            boxes = getattr(result, "boxes", None)
            if boxes is None or getattr(boxes, "xyxy", None) is None:
                return []
            xyxy = tensor_array(boxes.xyxy)
            confs = tensor_array(boxes.conf).reshape(-1)
            classes = tensor_array(boxes.cls).reshape(-1)
            h, w = frame.shape[:2]
            answer: list[Detection] = []
            for coords, score, cls in zip(xyxy, confs, classes):
                x0, y0, x1, y1 = [int(round(float(v))) for v in coords]
                x0, x1 = sorted((int(clamp(x0, 0, w - 1)), int(clamp(x1, 0, w - 1))))
                y0, y1 = sorted((int(clamp(y0, 0, h - 1)), int(clamp(y1, 0, h - 1))))
                if x1 <= x0 or y1 <= y0:
                    continue
                label = self.names.get(int(cls), str(int(cls)))
                kind = label_type(label)
                if kind is None:
                    continue
                cx_px = 0.5 * (x0 + x1)
                cy_px = 0.5 * (y0 + y1)
                cx = 2.0 * cx_px / max(1.0, w - 1) - 1.0
                cy = 2.0 * cy_px / max(1.0, h - 1) - 1.0
                area = ((x1 - x0) * (y1 - y0)) / float(max(1, w * h))
                bearing = -cx * 0.5 * self.fov
                answer.append(Detection(normalized(label), kind, float(score), (x0, y0, x1, y1), float(cx), float(cy), float(area), float(bearing)))
            return answer
        except Exception as exc:
            self.error = repr(exc)
            print(f"[{self.name}] inference_error={self.error}", flush=True)
            return None

    @staticmethod
    def _names(raw) -> dict[int, str]:
        if isinstance(raw, dict):
            return {int(k): normalized(v) for k, v in raw.items()}
        if isinstance(raw, (list, tuple)):
            return {i: normalized(v) for i, v in enumerate(raw)}
        return {}


class GroundPile:
    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height
        self.cx = 0.0
        self.stage = "NONE"
        self.kind = "NONE"
        self.conf = 0.0
        self.last = -1e9

    def detect(self, bgra: np.ndarray) -> dict:
        rows = ((int(self.h * .22), int(self.h * .60), "FAR"), (int(self.h * .60), int(self.h * .90), "NEAR"), (int(self.h * .90), self.h, "ON"))
        best = {"stage": "NONE", "kind": "NONE", "cx": 0.0, "confidence": 0.0, "span": 0.0, "area": 0.0, "bottom": 0.0}
        for y0, y1, stage in rows:
            result = self._band(bgra, y0, y1)
            if result["kind"] == "NONE":
                continue
            span = result["span"]
            area = result["area"]
            bottom = result["bottom"]
            if stage == "FAR":
                valid = span >= .075 and area >= .009
                score = .55 * clamp((span - .075) / .24, 0.0, 1.0) + .45 * clamp((area - .009) / .07, 0.0, 1.0)
            elif stage == "NEAR":
                valid = span >= .11 and area >= .012
                score = .55 * clamp((span - .11) / .38, 0.0, 1.0) + .45 * clamp((area - .012) / .10, 0.0, 1.0)
            else:
                valid = span >= .20 and area >= .030 and bottom >= .92
                score = .52 * clamp((span - .20) / .60, 0.0, 1.0) + .48 * clamp((area - .03) / .25, 0.0, 1.0)
            if valid and score >= best["confidence"]:
                best = {"stage": stage, "kind": result["kind"], "cx": result["cx"], "confidence": score, "span": span, "area": area, "bottom": bottom}
        a = .30
        if best["stage"] == "NONE":
            self.stage, self.kind, self.conf = "NONE", "NONE", 0.0
            return best
        self.cx = (1.0 - a) * self.cx + a * best["cx"]
        self.stage, self.kind, self.conf = best["stage"], best["kind"], best["confidence"]
        best["cx"] = self.cx
        return best

    def _band(self, bgra: np.ndarray, y0: int, y1: int) -> dict:
        step_x, step_y = 4, 3
        sampled = 0
        colored = 0
        sx = 0.0
        sw = 0.0
        max_y = -1
        best_run = 0
        best_kind = "NONE"
        for y in range(y0, y1, step_y):
            run = 0
            run_kind = "NONE"
            for x in range(0, self.w, step_x):
                b, g, r = bgra[y, x, :3].astype(np.float32) / 255.0
                kind = self._classify(float(r), float(g), float(b))
                sampled += 1
                if kind is None:
                    if run > best_run:
                        best_run, best_kind = run, run_kind
                    run, run_kind = 0, "NONE"
                    continue
                colored += 1
                sx += x
                sw += 1.0
                max_y = max(max_y, y)
                if kind == run_kind:
                    run += 1
                else:
                    if run > best_run:
                        best_run, best_kind = run, run_kind
                    run, run_kind = 1, kind
            if run > best_run:
                best_run, best_kind = run, run_kind
        cx = 0.0 if sw <= 0.0 else 2.0 * (sx / sw) / max(1.0, self.w - 1) - 1.0
        return {"kind": best_kind, "cx": cx, "span": best_run * step_x / float(self.w), "area": colored / float(max(1, sampled)), "bottom": 0.0 if max_y < 0 else max_y / float(max(1, self.h - 1))}

    @staticmethod
    def _classify(r: float, g: float, b: float) -> str | None:
        mx = max(r, g, b)
        mn = min(r, g, b)
        d = mx - mn
        if mx < .18 or (0.0 if mx < 1e-9 else d / mx) < .22:
            return None
        if d < 1e-9:
            hue = 0.0
        elif mx == r:
            hue = (60.0 * ((g - b) / d)) % 360.0
        elif mx == g:
            hue = 60.0 * ((b - r) / d) + 120.0
        else:
            hue = 60.0 * ((r - g) / d) + 240.0
        if hue >= 350.0 or hue <= 14.0:
            return "apple"
        if 16.0 <= hue <= 52.0:
            return "orange"
        return None


class LamloumFinal:
    def __init__(self):
        self.robot = Robot()
        self.step_ms = int(self.robot.getBasicTimeStep())
        self.dt = max(.001, self.step_ms / 1000.0)
        self.name = self.robot.getName()
        self.seed = stable_fraction(self.name)
        self.side = 1.0 if self.seed >= .5 else -1.0
        self.camera = self._device(C.CAMERA)
        self.lidar = self._device(C.LIDAR)
        self.rear = self._device(C.REAR_SONAR)
        self.front_sonar = self._device(C.FRONT_SONAR)
        self.psd = self._device(C.FRONT_PSD)
        self.camera.enable(self.step_ms)
        self.lidar.enable(self.step_ms)
        self.rear.enable(self.step_ms)
        self.front_sonar.enable(self.step_ms)
        self.psd.enable(self.step_ms)
        self.width = int(self.camera.getWidth())
        self.height = int(self.camera.getHeight())
        self.fov = float(self.camera.getFov())
        self.hres = int(self.lidar.getHorizontalResolution())
        self.lidar_fov = float(self.lidar.getFov())
        self.lidar_max = float(self.lidar.getMaxRange())
        self.angles = np.linspace(-.5 * self.lidar_fov, .5 * self.lidar_fov, self.hres, dtype=np.float32)
        self.motors = {}
        for n in C.MOTORS:
            m = self._device(n)
            m.setPosition(float("inf"))
            m.setVelocity(0.0)
            self.motors[n] = m
        self.encoders = []
        for n in C.ENCODERS:
            try:
                e = self.robot.getDevice(n)
                if e is not None:
                    e.enable(self.step_ms)
                    self.encoders.append(e)
            except Exception:
                pass
        if torch is not None:
            try:
                torch.set_num_threads(1)
            except Exception:
                pass
        here = Path(__file__).resolve().parent
        self.fruit_model = Model("FRUIT_MODEL", here / "models" / "fruits_y11s_final" / "weights" / "best.pt", C.FRUIT_CONF, self.fov, self.width, 416)
        self.flag_model = Model("FLAG_MODEL", here / "models" / "flags_yolo11n_1000_finetune_v2" / "weights" / "best.pt", C.FLAG_CONF, self.fov, self.width, 352)
        self.fruit_ready = self.fruit_model.load()
        self.flag_ready = self.flag_model.load()
        self.ground = GroundPile(self.width, self.height)
        self.fruit_track = TemporalTarget(C.TARGET_CONFIRM, C.TARGET_LOST)
        self.flag_track = TemporalTarget(C.TARGET_CONFIRM, C.FLAG_LOST)
        self.fruits: list[Detection] = []
        self.flags: list[Detection] = []
        self.frame: np.ndarray | None = None
        self.raw_bgra: np.ndarray | None = None
        self.last_camera = -1e9
        self.last_fruit = -1e9
        self.last_flag = -1e9
        self.last_ground = -1e9
        self.last_lidar = -1e9
        self.ranges = np.full(self.hres, self.lidar_max, dtype=np.float32)
        self.points = np.empty((0, 2), dtype=np.float32)
        self.sectors = {"front": self.lidar_max, "left": self.lidar_max, "right": self.lidar_max, "front_left": self.lidar_max, "front_right": self.lidar_max}
        self.state = "BOOT"
        self.state_t = 0.0
        self.cargo: str | None = None
        self.pickup_attempts = 0
        self.pickup_candidate: Detection | None = None
        self.apple_collected = 0
        self.orange_collected = 0
        self.apple_deposited = 0
        self.orange_deposited = 0
        self.last_plan_t = -1e9
        self.last_plan = Plan(0.0, 0.0, "BOOT", 0.0, 0.0)
        self.left_cmd = 0.0
        self.right_cmd = 0.0
        self.applied_v = 0.0
        self.applied_w = 0.0
        self.blocked_since: float | None = None
        self.last_log = -1e9
        self.dashboard_ok = C.DASHBOARD and cv2 is not None
        self.window = f"Lamloum Final | {self.name}"
        print(f"[START] robot={self.name} fov={self.fov:.3f} lidar_fov={self.lidar_fov:.3f} hres={self.hres} fruit_model={self.fruit_ready} flag_model={self.flag_ready}", flush=True)

    def _device(self, name: str):
        d = self.robot.getDevice(name)
        if d is None:
            raise RuntimeError(f"Required device not found: {name}")
        return d

    def set_state(self, state: str, t: float, reason: str) -> None:
        if state != self.state:
            print(f"[FSM] t={t:.2f} robot={self.name} {self.state}->{state} reason={reason}", flush=True)
            self.state = state
            self.state_t = t

    def capture(self) -> bool:
        raw = self.camera.getImage()
        if raw is None:
            return False
        data = np.frombuffer(raw, dtype=np.uint8)
        if data.size != self.width * self.height * 4:
            return False
        self.raw_bgra = data.reshape((self.height, self.width, 4))
        self.frame = np.ascontiguousarray(self.raw_bgra[:, :, :3])
        return True

    def estimate_fruit_distance(self, det: Detection) -> float:
        diameter = C.FRUIT_SIZE[det.kind]
        x0, y0, x1, y1 = det.box
        px = max(2.0, .5 * ((x1 - x0) + (y1 - y0)))
        focal = .5 * self.width / max(1e-6, math.tan(.5 * self.fov))
        return clamp(diameter * focal / px, .08, 12.0)

    def update_perception(self, t: float) -> None:
        if t - self.last_camera < C.CAMERA_PERIOD:
            return
        self.last_camera = t
        if not self.capture():
            return
        if self.raw_bgra is not None and t - self.last_ground >= C.GROUND_PERIOD:
            self.last_ground = t
            self.ground.detect(self.raw_bgra)
        needs_fruit = self.cargo is None or self.state in {"APPROACH_FRUIT", "SCOOP", "PICKUP_VERIFY"}
        needs_flag = self.cargo is not None
        if needs_fruit and self.fruit_ready and self.frame is not None and t - self.last_fruit >= C.FRUIT_PERIOD:
            self.last_fruit = t
            result = self.fruit_model.infer(self.frame)
            if result is not None:
                self.fruits = []
                for d in result:
                    d.distance = self.estimate_fruit_distance(d)
                    self.fruits.append(d)
                self.fruit_track.update(self.fruits, t, lambda d: float(d.distance or 9.0) + .38 * abs(d.cx) - .25 * d.confidence)
        if needs_flag and self.flag_ready and self.frame is not None and t - self.last_flag >= C.FLAG_PERIOD:
            self.last_flag = t
            result = self.flag_model.infer(self.frame)
            if result is not None:
                self.flags = result
                selected = [d for d in result if self.cargo is not None and d.kind == self.cargo]
                self.flag_track.update(selected, t, lambda d: .55 * abs(d.cx) - 1.4 * d.area - .30 * d.confidence)

    def update_lidar(self, t: float) -> None:
        values = np.asarray(self.lidar.getRangeImage(), dtype=np.float32)
        if values.size != self.hres:
            return
        self.ranges = values
        valid = np.isfinite(values) & (values >= C.LIDAR_MIN) & (values <= min(C.LIDAR_PLAN_RANGE, self.lidar_max))
        rr = values[valid]
        aa = self.angles[valid]
        if rr.size:
            self.points = np.column_stack((rr * np.cos(aa), rr * np.sin(aa))).astype(np.float32)
            if len(self.points) > 220:
                self.points = self.points[np.linspace(0, len(self.points) - 1, 220).astype(int)]
        else:
            self.points = np.empty((0, 2), dtype=np.float32)
        self.sectors = {
            "front": self.sector_min(-18, 18),
            "left": self.sector_min(35, 90),
            "right": self.sector_min(-90, -35),
            "front_left": self.sector_min(10, 48),
            "front_right": self.sector_min(-48, -10),
        }
        self.last_lidar = t

    def sector_min(self, lo_deg: float, hi_deg: float) -> float:
        lo, hi = math.radians(lo_deg), math.radians(hi_deg)
        mask = (self.angles >= lo) & (self.angles <= hi)
        vals = self.ranges[mask]
        good = vals[np.isfinite(vals) & (vals >= C.LIDAR_MIN)]
        if good.size == 0:
            return self.lidar_max
        return float(np.min(good))

    def sonar_value(self, device, default: float) -> float:
        try:
            value = float(device.getValue())
            if math.isfinite(value) and .03 <= value <= 3.2:
                return value
        except Exception:
            pass
        return default

    def rear_clear(self) -> bool:
        return self.sonar_value(self.rear, 0.0) >= C.REAR_MIN

    def peer_distance(self) -> float:
        mask = np.abs(self.angles) <= math.radians(16)
        values = self.ranges[mask]
        good = values[np.isfinite(values) & (values > .12) & (values < 1.8)]
        if good.size < 4:
            return 0.0
        d = float(np.min(good))
        expected = int(max(4, .12 / max(.02, d) * self.hres / max(.1, self.lidar_fov)))
        return d if good.size >= expected else 0.0

    def clearance(self, v: float, w: float) -> float:
        if self.points.size == 0:
            return self.lidar_max - C.ROBOT_RADIUS
        x = 0.0
        y = 0.0
        heading = 0.0
        minimum = float(np.min(np.hypot(self.points[:, 0], self.points[:, 1])) - C.ROBOT_RADIUS)
        steps = max(1, int(C.PLAN_HORIZON / C.PLAN_DT))
        for _ in range(steps):
            heading += w * C.PLAN_DT
            x += v * math.cos(heading) * C.PLAN_DT
            y += v * math.sin(heading) * C.PLAN_DT
            distances = np.hypot(self.points[:, 0] - x, self.points[:, 1] - y)
            minimum = min(minimum, float(np.min(distances) - C.ROBOT_RADIUS))
        return minimum

    def peer_boundary_safe(self, v: float, w: float, d: float) -> bool:
        if d <= 0.0 or v <= 0.0:
            return True
        limit = max(.20, .5 * d - .08)
        projected = v * C.PLAN_HORIZON
        return projected <= limit or abs(w) > .55

    def plan(self, t: float, desired_v: float, desired_w: float) -> Plan:
        if t - self.last_plan_t < C.PLAN_PERIOD:
            return self.last_plan
        self.last_plan_t = t
        front = min(self.sectors["front"], self.sonar_value(self.front_sonar, self.lidar_max))
        if desired_v > 0.0:
            cap = clamp((front - C.FRONT_STOP) / max(.01, C.FRONT_SLOW - C.FRONT_STOP), 0.0, 1.0)
            desired_v *= cap
        pd = self.peer_distance()
        if pd > 0.0:
            desired_v = min(desired_v, clamp(.5 * pd - .12, 0.0, C.SEARCH_V))
        if desired_v <= .005 and abs(desired_w) <= .005:
            self.last_plan = Plan(0.0, 0.0, "HOLD", self.clearance(0.0, 0.0), pd)
            return self.last_plan
        v_values = [desired_v * f for f in (1.0, .76, .52, .30, .0)]
        base = clamp(desired_w, -C.MAX_W, C.MAX_W)
        w_values = [base, clamp(base + .42, -C.MAX_W, C.MAX_W), clamp(base - .42, -C.MAX_W, C.MAX_W), .0, .60, -.60, 1.05, -1.05]
        best: Plan | None = None
        best_score = -1e9
        for v in v_values:
            for w in w_values:
                clear = self.clearance(v, w)
                if clear < C.SAFETY_MARGIN:
                    continue
                if not self.peer_boundary_safe(v, w, pd):
                    continue
                alignment = 1.0 - min(1.0, abs(w - base) / (2.0 * C.MAX_W))
                clear_score = clamp((clear - C.SAFETY_MARGIN) / .75, 0.0, 1.0)
                speed_score = v / max(.01, C.MAX_V)
                smooth = 1.0 - min(1.0, abs(w - self.applied_w) / (2.0 * C.MAX_W))
                score = 1.28 * clear_score + .96 * alignment + .55 * speed_score + .16 * smooth
                if score > best_score:
                    best_score = score
                    best = Plan(v, w, "DWA", clear, pd)
        if best is not None and best.v > .015:
            self.blocked_since = None
            self.last_plan = best
            return best
        left = min(self.sectors["left"], self.sectors["front_left"])
        right = min(self.sectors["right"], self.sectors["front_right"])
        direction = 1.0 if left >= right else -1.0
        if abs(base) > .22 and ((base > 0.0 and left + .10 >= right) or (base < 0.0 and right + .10 >= left)):
            direction = 1.0 if base > 0.0 else -1.0
        w = direction * .92
        clear = self.clearance(0.0, w)
        if clear >= C.SAFETY_MARGIN:
            if self.blocked_since is None:
                self.blocked_since = t
            self.last_plan = Plan(0.0, w, "TURN_CLEAR", clear, pd)
            return self.last_plan
        if self.blocked_since is None:
            self.blocked_since = t
        self.last_plan = Plan(0.0, 0.0, "BLOCKED", clear, pd)
        return self.last_plan

    def apply(self, v: float, w: float) -> None:
        left = (v - .5 * C.TRACK * w) / C.WHEEL_RADIUS
        right = (v + .5 * C.TRACK * w) / C.WHEEL_RADIUS
        scale = min(1.0, C.WHEEL_LIMIT / max(C.WHEEL_LIMIT, abs(left), abs(right)))
        left *= scale
        right *= scale
        delta = C.WHEEL_SLEW * self.dt
        self.left_cmd += clamp(left - self.left_cmd, -delta, delta)
        self.right_cmd += clamp(right - self.right_cmd, -delta, delta)
        for n in C.LEFT:
            self.motors[n].setVelocity(self.left_cmd)
        for n in C.RIGHT:
            self.motors[n].setVelocity(self.right_cmd)
        self.applied_v = .5 * C.WHEEL_RADIUS * (self.left_cmd + self.right_cmd)
        self.applied_w = C.WHEEL_RADIUS * (self.right_cmd - self.left_cmd) / C.TRACK

    def target_motion(self, target: Detection, speed: float, gain: float = 1.7) -> tuple[float, float]:
        w = clamp(-gain * target.cx, -C.MAX_W, C.MAX_W)
        v = speed * clamp(1.0 - .62 * abs(target.cx), .25, 1.0)
        return v, w

    def search_motion(self, t: float) -> tuple[float, float, str]:
        phase = 2.0 * math.pi * self.seed
        turn = .36 * math.sin(.27 * t + phase) + .16 * self.side
        return C.SEARCH_V, turn, "SEARCH"

    def matching_pile(self) -> bool:
        return self.cargo is not None and self.ground.kind == self.cargo and self.ground.stage != "NONE" and self.ground.conf >= .18

    def update_behavior(self, t: float) -> tuple[float, float, str]:
        fruit = self.fruit_track.fresh(t)
        flag = self.flag_track.fresh(t)
        age = t - self.state_t
        if not self.fruit_ready or not self.flag_ready:
            self.set_state("FAULT_HOLD", t, "model_unavailable")
        if self.state == "BOOT":
            if t >= 1.0 and self.fruit_ready and self.flag_ready:
                self.set_state("SEARCH", t, "sensors_ready")
            return 0.0, 0.0, "BOOT"
        if self.state == "FAULT_HOLD":
            return 0.0, 0.0, "FAULT_HOLD"
        if self.state == "SEARCH":
            self.cargo = None
            if fruit is not None:
                self.pickup_attempts = 0
                self.set_state("APPROACH_FRUIT", t, "fruit_locked")
                return self.target_motion(fruit, C.APPROACH_V) + ("FRUIT_TARGET",)
            return self.search_motion(t)
        if self.state == "APPROACH_FRUIT":
            if fruit is None:
                self.set_state("SEARCH", t, "fruit_lost")
                return self.search_motion(t)
            close = (fruit.distance is not None and fruit.distance <= C.FRUIT_CLOSE_DIST) or fruit.area >= C.FRUIT_CLOSE_AREA
            if close and abs(fruit.cx) <= .16:
                self.pickup_candidate = fruit
                self.set_state("SCOOP", t, "fruit_centered_close")
            return self.target_motion(fruit, C.CLOSE_V if close else C.APPROACH_V) + ("APPROACH_FRUIT",)
        if self.state == "SCOOP":
            if age >= C.SCOOP_DURATION:
                self.set_state("PICKUP_VERIFY", t, "scoop_complete")
                return 0.0, 0.0, "PICKUP_VERIFY"
            if fruit is not None:
                return self.target_motion(fruit, .085, 1.25) + ("SCOOP",)
            return .080, 0.0, "SCOOP"
        if self.state == "PICKUP_VERIFY":
            if age < C.PICKUP_VERIFY_DURATION:
                return 0.0, 0.0, "PICKUP_VERIFY"
            seen_near = fruit is not None and ((fruit.distance is not None and fruit.distance < .48) or fruit.area > .010)
            if not seen_near and self.pickup_candidate is not None:
                self.cargo = self.pickup_candidate.kind
                if self.cargo == "apple":
                    self.apple_collected += 1
                else:
                    self.orange_collected += 1
                self.fruit_track.clear()
                self.flag_track.clear()
                self.set_state("FIND_FLAG", t, "pickup_visual_verify")
                return 0.0, 0.0, "CARRYING"
            self.pickup_attempts += 1
            if self.pickup_attempts >= C.PICKUP_RETRIES:
                self.fruit_track.clear()
                self.set_state("SEARCH", t, "pickup_not_verified")
                return self.search_motion(t)
            self.set_state("APPROACH_FRUIT", t, "pickup_retry")
            return 0.0, 0.0, "PICKUP_RETRY"
        if self.state == "FIND_FLAG":
            if self.matching_pile():
                self.set_state("GROUND_ALIGN", t, "matching_ground_seen")
            elif flag is not None:
                self.set_state("APPROACH_FLAG", t, "matching_flag_locked")
            return 0.0, .60 * self.side, "FIND_FLAG"
        if self.state == "APPROACH_FLAG":
            if self.matching_pile():
                self.set_state("GROUND_ALIGN", t, "ground_seen")
            elif flag is None:
                self.set_state("FIND_FLAG", t, "flag_lost")
                return 0.0, .60 * self.side, "FIND_FLAG"
            elif flag.area >= C.FLAG_CLOSE_AREA:
                self.set_state("GROUND_ALIGN", t, "flag_near")
            return self.target_motion(flag, C.APPROACH_V, 1.35) + ("APPROACH_FLAG",)
        if self.state == "GROUND_ALIGN":
            if self.matching_pile():
                if self.ground.stage == "ON":
                    self.set_state("DEPOSIT_DWELL", t, "on_matching_pile")
                    return 0.0, 0.0, "DEPOSIT"
                speed = .12 if self.ground.stage == "FAR" else .065
                return speed * clamp(1.0 - .65 * abs(self.ground.cx), .20, 1.0), clamp(-1.55 * self.ground.cx, -C.MAX_W, C.MAX_W), "GROUND_ALIGN"
            if flag is not None:
                self.set_state("APPROACH_FLAG", t, "reacquire_flag")
                return self.target_motion(flag, .09, 1.30) + ("APPROACH_FLAG",)
            if age > 7.0:
                self.set_state("FIND_FLAG", t, "ground_timeout")
            return .045, .62 * self.side, "GROUND_SCAN"
        if self.state == "DEPOSIT_DWELL":
            if age >= C.PILE_ON_DWELL:
                self.set_state("SAFE_REVERSE", t, "deposit_complete")
            return 0.0, 0.0, "DEPOSIT_DWELL"
        if self.state == "SAFE_REVERSE":
            if not self.rear_clear():
                self.set_state("SAFE_HOLD", t, "rear_not_clear")
                return 0.0, 0.0, "SAFE_HOLD"
            if age >= C.REVERSE_DURATION:
                self.set_state("EXIT_TURN", t, "reverse_complete")
                return 0.0, 0.0, "EXIT_TURN"
            return -.085, 0.0, "SAFE_REVERSE"
        if self.state == "EXIT_TURN":
            if age >= C.EXIT_TURN_DURATION:
                if self.cargo == "apple":
                    self.apple_deposited += 1
                elif self.cargo == "orange":
                    self.orange_deposited += 1
                self.cargo = None
                self.flag_track.clear()
                self.set_state("SEARCH", t, "task_cycle_complete")
                return self.search_motion(t)
            return 0.0, .82 * self.side, "EXIT_TURN"
        if self.state == "RECOVERY_REVERSE":
            if not self.rear_clear():
                self.set_state("SAFE_HOLD", t, "recovery_rear_blocked")
                return 0.0, 0.0, "SAFE_HOLD"
            if age >= C.RECOVERY_REVERSE_DURATION:
                self.set_state("RECOVERY_TURN", t, "recovery_reverse_complete")
                return 0.0, 0.0, "RECOVERY_TURN"
            return -.070, 0.0, "RECOVERY_REVERSE"
        if self.state == "RECOVERY_TURN":
            if age >= C.RECOVERY_TURN_DURATION:
                self.blocked_since = None
                self.set_state("FIND_FLAG" if self.cargo else "SEARCH", t, "recovery_complete")
            return 0.0, .92 * self.side, "RECOVERY_TURN"
        if self.state == "SAFE_HOLD":
            if self.rear_clear() and self.sectors["front"] > C.FRONT_STOP + .18:
                self.set_state("FIND_FLAG" if self.cargo else "SEARCH", t, "clear_after_hold")
            return 0.0, 0.0, "SAFE_HOLD"
        self.set_state("SAFE_HOLD", t, "unknown_state")
        return 0.0, 0.0, "SAFE_HOLD"

    def dashboard(self, t: float, plan: Plan) -> None:
        if not self.dashboard_ok or self.frame is None:
            return
        try:
            img = self.frame.copy()
            cv2.rectangle(img, (0, 0), (self.width, 112), (18, 18, 18), -1)
            lines = [
                f"{self.name}  STATE: {self.state}  CARGO: {self.cargo or 'NONE'}",
                f"COLLECTED A:{self.apple_collected} O:{self.orange_collected}  DEPOSITED A:{self.apple_deposited} O:{self.orange_deposited}",
                f"PILE: {self.ground.kind.upper()} {self.ground.stage} conf={self.ground.conf:.2f} cx={self.ground.cx:+.2f}",
                f"NAV: {plan.mode} v={plan.v:+.2f} w={plan.w:+.2f} clr={plan.clearance:.2f} front={self.sectors['front']:.2f} peer_half={0.5*plan.peer_distance:.2f}",
            ]
            for i, line in enumerate(lines):
                cv2.putText(img, line, (10, 22 + i * 23), cv2.FONT_HERSHEY_SIMPLEX, .52, (230, 230, 230), 1, cv2.LINE_AA)
            for det in self.fruits:
                x0, y0, x1, y1 = det.box
                cv2.rectangle(img, (x0, y0), (x1, y1), (20, 220, 80), 2)
                cv2.putText(img, f"fruit:{det.kind} {det.confidence:.2f}", (x0, max(126, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 220, 80), 1, cv2.LINE_AA)
            for det in self.flags:
                x0, y0, x1, y1 = det.box
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 190, 255), 2)
                cv2.putText(img, f"flag:{det.kind} {det.confidence:.2f}", (x0, min(self.height - 8, y1 + 16)), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 190, 255), 1, cv2.LINE_AA)
            cv2.imshow(self.window, img)
            cv2.waitKey(1)
        except Exception:
            self.dashboard_ok = False

    def log(self, t: float, plan: Plan, mode: str) -> None:
        if t - self.last_log < .50:
            return
        self.last_log = t
        fruit = self.fruit_track.fresh(t)
        flag = self.flag_track.fresh(t)
        fruit_text = "NONE" if fruit is None else f"{fruit.kind}:{fruit.confidence:.2f}:{fruit.distance:.2f}"
        flag_text = "NONE" if flag is None else f"{flag.kind}:{flag.confidence:.2f}:{flag.area:.3f}"
        print(f"[STATUS] t={t:.2f} robot={self.name} state={self.state} cargo={self.cargo or 'NONE'} mode={mode} fruit={fruit_text} flag={flag_text} pile={self.ground.kind}:{self.ground.stage}:{self.ground.conf:.2f} plan={plan.mode} clear={plan.clearance:.2f} front={self.sectors['front']:.2f} peer_half={.5*plan.peer_distance:.2f} collected={self.apple_collected}/{self.orange_collected} deposited={self.apple_deposited}/{self.orange_deposited}", flush=True)

    def run(self) -> None:
        while self.robot.step(self.step_ms) != -1:
            t = float(self.robot.getTime())
            self.update_lidar(t)
            self.update_perception(t)
            desired_v, desired_w, mode = self.update_behavior(t)
            if self.state in {"SAFE_REVERSE", "RECOVERY_REVERSE"}:
                plan = Plan(desired_v, desired_w, mode, self.clearance(0.0, 0.0), self.peer_distance())
            else:
                plan = self.plan(t, desired_v, desired_w)
            if self.blocked_since is not None and t - self.blocked_since >= C.BLOCKED_RECOVERY_DELAY and self.state not in {"RECOVERY_REVERSE", "RECOVERY_TURN", "SAFE_REVERSE", "SAFE_HOLD", "DEPOSIT_DWELL"}:
                if self.rear_clear():
                    self.set_state("RECOVERY_REVERSE", t, "blocked_recovery")
                    plan = Plan(-.070, 0.0, "RECOVERY_REVERSE", self.clearance(0.0, 0.0), self.peer_distance())
                else:
                    self.set_state("SAFE_HOLD", t, "blocked_rear_unknown")
                    plan = Plan(0.0, 0.0, "SAFE_HOLD", self.clearance(0.0, 0.0), self.peer_distance())
            self.apply(plan.v, plan.w)
            self.dashboard(t, plan)
            self.log(t, plan, mode)


if __name__ == "__main__":
    LamloumFinal().run()
