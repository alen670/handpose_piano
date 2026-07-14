"""
钢琴模块 —— 琴键定义、绘制、声音播放
支持两种发声方式：
  1. winsound.Beep（Windows 自带，无需额外安装）
  2. pygame + numpy 合成音色（音质更好，需 pip install pygame numpy）
"""

import cv2
import numpy as np
import threading
import warnings

# ============================================================
#  音符频率表（Hz）—— 一个八度 C4 ~ B4 + 黑键
# ============================================================
NOTE_FREQS = {
    'C4':  262,  'C#4': 277,  'D4':  294,  'D#4': 311,
    'E4':  330,  'F4':  349,  'F#4': 370,  'G4':  392,
    'G#4': 415,  'A4':  440,  'A#4': 466,  'B4':  494,
    'C5':  523,  'C#5': 554,  'D5':  587,  'D#5': 622,
    'E5':  659,  'F5':  698,  'F#5': 740,  'G5':  784,
    'G#5': 831,  'A5':  880,  'A#5': 932,  'B5':  988,
}

# 白键排列（两个八度）
WHITE_NOTE_ORDER = [
    'C4','D4','E4','F4','G4','A4','B4',
    'C5','D5','E5','F5','G5','A5','B5',
]

# 黑键放置位置：放在第几个白键之后（0-based）
BLACK_KEY_POSITIONS = {
    'C#4': 1,   # C-D 之间
    'D#4': 2,   # D-E 之间
    'F#4': 4,   # F-G 之间
    'G#4': 5,   # G-A 之间
    'A#4': 6,   # A-B 之间
}


# ============================================================
#  声音引擎
# ============================================================
class SoundEngine:
    """统一的声音播放接口，自动选择可用后端"""

    def __init__(self):
        self.backend = self._init_backend()

    def _init_backend(self):
        """尝试初始化 pygame，失败则回退到 winsound"""
        try:
            import pygame
            pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            self.pygame = pygame
            self._sounds = {}
            self._init_pygame_sounds()
            print("[Sound] 使用 pygame 引擎（合成音色）")
            return 'pygame'
        except Exception:
            print("[Sound] pygame 不可用，回退到 winsound.Beep")
            return 'winsound'

    def _init_pygame_sounds(self):
        """用 numpy 合成钢琴音色并创建 pygame Sound 对象"""
        for note_name, freq in NOTE_FREQS.items():
            self._sounds[note_name] = self._synthesize_tone(freq)

    def _synthesize_tone(self, freq, duration=0.35, sample_rate=22050):
        """合成带衰减包络的钢琴音色"""
        n_samples = int(sample_rate * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False)

        # 基频 + 少量泛音（模拟钢琴音色）
        tone = (np.sin(2 * np.pi * freq * t) * 0.7 +
                np.sin(2 * np.pi * freq * 2 * t) * 0.15 +
                np.sin(2 * np.pi * freq * 3 * t) * 0.08)

        # ADSR 包络：Attack-Decay-Sustain-Release
        attack  = int(0.005 * sample_rate)
        decay   = int(0.10  * sample_rate)
        release = int(0.15  * sample_rate)
        sustain_level = 0.4

        envelope = np.ones(n_samples) * sustain_level
        if attack > 0:
            envelope[:attack] = np.linspace(0, 1, attack)
        if decay > attack:
            envelope[attack:attack + decay] = np.linspace(1, sustain_level, decay)
        if release > 0 and n_samples > release:
            envelope[-release:] = np.linspace(sustain_level, 0, release)

        tone = tone * envelope
        tone = np.clip(tone * 32767, -32768, 32767).astype(np.int16)
        stereo = np.column_stack([tone, tone])

        return self.pygame.sndarray.make_sound(stereo)

    def play(self, note_name):
        """播放指定音符"""
        freq = NOTE_FREQS.get(note_name, 440)
        if self.backend == 'pygame':
            sound = self._sounds.get(note_name)
            if sound:
                sound.play()
        else:
            # winsound 在子线程中播放，避免阻塞主循环
            threading.Thread(
                target=self._winsound_play,
                args=(freq, 250),
                daemon=True
            ).start()

    @staticmethod
    def _winsound_play(freq, duration_ms):
        """Windows 系统蜂鸣器播放"""
        try:
            import winsound
            winsound.Beep(int(freq), duration_ms)
        except Exception:
            pass  # 某些系统可能禁用 Beep，静默忽略


# ============================================================
#  琴键类
# ============================================================
class PianoKey:
    """单个琴键 —— 3D 立体风格"""

    # ── 极光冰魄 配色 ──
    WHITE_TOP    = (235, 225, 210)   # 白键顶面：冰白
    WHITE_FRONT  = (210, 195, 185)   # 白键正面：冰霜蓝
    WHITE_SIDE   = (165, 148, 140)   # 白键右侧阴影
    WHITE_GAP    = (55, 48, 38)      # 键缝
    WHITE_HOVER  = (230, 210, 180)   # 悬停
    WHITE_PRESS  = (180, 250, 160)   # 按下：极光绿

    BLACK_TOP    = (85, 72, 60)      # 黑键顶面：深海蓝
    BLACK_FRONT  = (55, 40, 32)      # 黑键正面
    BLACK_SIDE   = (28, 18, 14)      # 黑键侧面
    BLACK_HOVER  = (130, 110, 85)    # 黑键悬停
    BLACK_PRESS  = (160, 240, 140)   # 黑键按下：极光绿

    def __init__(self, name, x1, x2, y1, y2, color_type, top_x1=None, top_x2=None):
        self.name = name
        self.x1, self.x2 = x1, x2          # 底部左右边界
        self.y1, self.y2 = y1, y2
        self.top_x1 = top_x1 if top_x1 is not None else x1  # 顶部左（透视）
        self.top_x2 = top_x2 if top_x2 is not None else x2  # 顶部右（透视）
        self.color_type = color_type
        self.pressed = False
        self.hovered = False         # 悬停预览
        self.flash_counter = 0

    def contains(self, x, y):
        """判断坐标是否在透视梯形琴键内"""
        # 用 y 比例插值计算该高度的左右边界
        if y < self.y1 or y > self.y2:
            return False
        t = (y - self.y1) / max(1, self.y2 - self.y1)  # 0=顶部, 1=底部
        lx = int(self.top_x1 + (self.x1 - self.top_x1) * t)
        rx = int(self.top_x2 + (self.x2 - self.top_x2) * t)
        return lx <= x <= rx

    def press(self):
        self.pressed = True
        self.flash_counter = 10

    def release(self):
        self.pressed = False
        self.flash_counter = max(0, self.flash_counter)

    def set_hover(self, state):
        self.hovered = state

    def update_animation(self):
        """每帧更新动画状态"""
        if self.flash_counter > 0:
            self.flash_counter -= 1
            if self.flash_counter == 0:
                self.pressed = False

    def draw(self, img):
        """3D 立体风格绘制琴键"""
        w = self.x2 - self.x1
        h = self.y2 - self.y1
        bevel = max(3, w // 20)  # 斜面宽度

        # --- 确定颜色 ---
        if self.pressed or self.flash_counter > 0:
            intensity = self.flash_counter / 10.0
            if self.color_type == 'white':
                front  = self._blend(self.WHITE_FRONT, self.WHITE_PRESS, intensity)
                top    = self._blend(self.WHITE_TOP, self.WHITE_PRESS, intensity)
                side   = self._blend(self.WHITE_SIDE, (140, 170, 155), intensity)
            else:
                front  = self._blend(self.BLACK_FRONT, self.BLACK_PRESS, intensity)
                top    = self._blend(self.BLACK_TOP, self.BLACK_PRESS, intensity)
                side   = self._blend(self.BLACK_SIDE, (60, 120, 100), intensity)
        elif self.hovered:
            if self.color_type == 'white':
                front  = self._blend(self.WHITE_FRONT, self.WHITE_HOVER, 0.4)
                top    = self._blend(self.WHITE_TOP, self.WHITE_HOVER, 0.3)
                side   = self.WHITE_SIDE
            else:
                front  = self._blend(self.BLACK_FRONT, self.BLACK_HOVER, 0.4)
                top    = self._blend(self.BLACK_TOP, self.BLACK_HOVER, 0.3)
                side   = self.BLACK_SIDE
        else:
            if self.color_type == 'white':
                front, top, side = self.WHITE_FRONT, self.WHITE_TOP, self.WHITE_SIDE
            else:
                front, top, side = self.BLACK_FRONT, self.BLACK_TOP, self.BLACK_SIDE

        # --- 3D 绘制 ---
        if self.color_type == 'white':
            self._draw_white_key_3d(img, front, top, side, bevel)
        else:
            self._draw_black_key_3d(img, front, top, side, bevel)

    # -------------------------------------------------------
    #  透视白键绘制
    # -------------------------------------------------------
    def _draw_white_key_3d(self, img, front_color, top_color, side_color, bevel):
        y1, y2 = self.y1, self.y2
        gap = 2
        drop = max(5, (y2 - y1) // 6)
        alpha = 0.62

        key_canvas = np.zeros_like(img)

        # 梯形四顶点
        bot_l, bot_r = self.x1, self.x2
        top_l, top_r = self.top_x1, self.top_x2
        # 主体区域（减去前脸下垂）
        inner_top_l = top_l + gap
        inner_top_r = top_r - gap
        inner_bot_l = bot_l + gap
        inner_bot_r = bot_r - gap

        # 1. 键缝暗底（略大于琴键的梯形）
        gap_pts = np.array([
            [top_l, y1], [top_r, y1],
            [bot_r, y2 - drop], [bot_l, y2 - drop]
        ], dtype=np.int32)
        cv2.fillPoly(key_canvas, [gap_pts], self.WHITE_GAP)

        # 2. 主体顶面梯形
        body_pts = np.array([
            [inner_top_l, y1],
            [inner_top_r, y1],
            [inner_bot_r, y2 - drop - gap],
            [inner_bot_l, y2 - drop - gap]
        ], dtype=np.int32)
        cv2.fillPoly(key_canvas, [body_pts], top_color)

        # 3. 前脸下垂面
        front_pts = np.array([
            [inner_bot_l, y2 - drop - gap],
            [inner_bot_r, y2 - drop - gap],
            [inner_bot_r, y2 - drop],
            [inner_bot_l, y2 - drop]
        ], dtype=np.int32)
        cv2.fillPoly(key_canvas, [front_pts], front_color)

        # 4. 前脸底部暗线
        cv2.line(key_canvas, (inner_bot_l, y2 - drop),
                 (inner_bot_r, y2 - drop),
                 self._darken(front_color, 0.6), 1)

        # 5. 右侧渐变阴影
        for i in range(bevel):
            t = i / bevel
            shade = self._darken(side_color, 1.0 - t * 0.7)
            sx1 = int(inner_bot_r - bevel + i)
            sy1 = y1 + 4
            sx2 = int(inner_bot_r - bevel + i) - int(t * 2)
            sy2 = y2 - drop - gap
            cv2.line(key_canvas, (sx1, sy1), (sx2, sy2), shade, 1)

        # 6. 顶面高光
        for i in range(bevel):
            shade = self._lighten(top_color, 1.0 - i / bevel * 0.6)
            y = y1 + i
            t_h = i / bevel * 0.3
            lx = int(inner_top_l + (inner_bot_l - inner_top_l) * t_h)
            rx = int(inner_top_r + (inner_bot_r - inner_top_r) * t_h)
            cv2.line(key_canvas, (lx, y), (rx, y), shade, 1)

        # 7. 左边高光
        cv2.line(key_canvas, (inner_top_l, y1 + 2),
                 (inner_bot_l, y2 - drop - gap),
                 self._lighten(front_color, 0.35), 1)

        # 8. 音符标签（去掉数字，只显示字母）
        text = self.name.replace('4', '').replace('5', '')
        mid_x = (inner_top_l + inner_top_r + inner_bot_l + inner_bot_r) // 4
        ty = y2 - drop - gap - 14
        cv2.putText(key_canvas, text, (mid_x - 8, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 135, 110), 1, cv2.LINE_AA)

        # 9. 按下效果——整键泛极光绿
        if self.pressed or self.flash_counter > 0:
            glow = (140, 245, 140)
            intensity = min(1.0, self.flash_counter / 8.0)
            # 主体叠加绿色调
            tint = self._blend(top_color, glow, intensity * 0.4)
            cv2.fillPoly(key_canvas, [body_pts], tint)
            # 前脸也叠加
            f_tint = self._blend(front_color, glow, intensity * 0.4)
            cv2.fillPoly(key_canvas, [front_pts], f_tint)
            # 底部强发光条
            cv2.line(key_canvas, (inner_bot_l + 2, y2 - drop - gap - 1),
                     (inner_bot_r - bevel - 2, y2 - drop - gap - 1), glow, 4)
            # 外发光光晕
            for j in range(1, 5):
                a = 1.0 - j / 5.0
                g = self._blend(glow, (22, 16, 30), a)
                cv2.line(key_canvas, (inner_bot_l + 2, y2 - drop - gap - 1 - j),
                         (inner_bot_r - bevel - 2, y2 - drop - gap - 1 - j), g, 2)
        elif self.hovered:
            glow = (200, 210, 200)
            cv2.line(key_canvas, (inner_bot_l + 2, y2 - drop - gap - 1),
                     (inner_bot_r - bevel - 2, y2 - drop - gap - 1), glow, 2)

        mask = key_canvas.astype(bool)
        img[mask] = cv2.addWeighted(key_canvas, alpha, img, 1 - alpha, 0)[mask]

    # -------------------------------------------------------
    #  透视黑键绘制
    # -------------------------------------------------------
    def _draw_black_key_3d(self, img, front_color, top_color, side_color, bevel):
        y1, y2 = self.y1, self.y2
        bot_l, bot_r = self.x1, self.x2
        top_l, top_r = self.top_x1, self.top_x2
        side_w = max(2, (bot_r - bot_l) // 6)
        alpha = 0.82  # 更不透明，贴合白键

        key_canvas = np.zeros_like(img)

        # 1. 底部投影（梯形）
        sh_pts = np.array([
            [top_l - 2, y1 + 2], [top_r + 2, y1 + 2],
            [bot_r + 4, y2 + 4], [bot_l - 4, y2 + 4]
        ], dtype=np.int32)
        cv2.fillPoly(key_canvas, [sh_pts], (18, 12, 8))

        # 2. 主体梯形
        body_pts = np.array([
            [top_l, y1 + bevel],
            [top_r, y1 + bevel],
            [bot_r - 1, y2],
            [bot_l + 1, y2]
        ], dtype=np.int32)
        cv2.fillPoly(key_canvas, [body_pts], front_color)

        # 3. 右侧 3D 阴影
        for i in range(side_w):
            t = i / side_w
            shade = self._darken(side_color, 1.0 - t * 0.6)
            sx1 = int(bot_r - side_w + i)
            sy1 = y1 + bevel + 2
            sx2 = int(bot_r - side_w + i) - int(t * 2)
            sy2 = y2 - 1
            cv2.line(key_canvas, (sx1, sy1), (sx2, sy2), shade, 1)

        # 4. 顶面高光
        for i in range(bevel):
            shade = self._lighten(top_color, 1.0 - i / bevel * 0.55)
            y = y1 + i
            t_h = i / bevel * 0.3
            lx = int(top_l + (bot_l - top_l) * t_h)
            rx = int(top_r + (bot_r - top_r) * t_h)
            cv2.line(key_canvas, (lx, y), (rx, y), shade, 1)

        # 5. 左边微高光
        cv2.line(key_canvas, (top_l + 1, y1 + bevel + 2),
                 (bot_l + 1, y2 - 1),
                 self._lighten(front_color, 0.25), 1)

        # 6. 按下效果——整键泛极光绿
        if self.pressed or self.flash_counter > 0:
            glow = (140, 245, 140)
            intensity = min(1.0, self.flash_counter / 8.0)
            tint = self._blend(front_color, glow, intensity * 0.35)
            cv2.fillPoly(key_canvas, [body_pts], tint)
            cv2.line(key_canvas, (bot_l + 3, y2 - 2),
                     (bot_r - side_w - 3, y2 - 2), glow, 4)
            for j in range(1, 3):
                a = 1.0 - j / 3.0
                g = self._blend(glow, (20, 14, 10), a)
                cv2.line(key_canvas, (bot_l + 3, y2 - 2 - j),
                         (bot_r - side_w - 3, y2 - 2 - j), g, 2)
        elif self.hovered:
            glow = (130, 120, 95)
            cv2.line(key_canvas, (bot_l + 3, y2 - 2),
                     (bot_r - side_w - 3, y2 - 2), glow, 2)

        mask = key_canvas.astype(bool)
        img[mask] = cv2.addWeighted(key_canvas, alpha, img, 1 - alpha, 0)[mask]

    # -------------------------------------------------------
    #  圆角矩形绘制工具
    # -------------------------------------------------------
    @staticmethod
    def _rounded_rect(img, x1, y1, x2, y2, r, color, thickness):
        """绘制填充圆角矩形"""
        r = min(r, (x2 - x1) // 2, (y2 - y1) // 2)
        if r <= 0:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
            return
        # 主体
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, thickness)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, thickness)
        # 四角圆
        cv2.circle(img, (x1 + r, y1 + r), r, color, thickness)
        cv2.circle(img, (x2 - r, y1 + r), r, color, thickness)
        cv2.circle(img, (x1 + r, y2 - r), r, color, thickness)
        cv2.circle(img, (x2 - r, y2 - r), r, color, thickness)

    # -------------------------------------------------------
    #  3D 黑键绘制
    # -------------------------------------------------------
    def _draw_black_key_3d(self, img, front_color, top_color, shadow_color, bevel):
        x1, x2 = self.x1, self.x2
        y1, y2 = self.y1, self.y2
        bw = x2 - x1  # 黑键宽度

        # 1. 底部阴影
        shadow_pts = np.array([
            [x1 - 2, y2],
            [x2 + 2, y2],
            [x2 + 4, y2 + 4],
            [x1 - 4, y2 + 4]
        ], dtype=np.int32)
        cv2.fillPoly(img, [shadow_pts], (18, 16, 14))

        # 2. 键体正面
        cv2.rectangle(img, (x1 + 1, y1 + bevel), (x2 - 1, y2),
                      front_color, cv2.FILLED)

        # 3. 右侧面（3D 挤出）
        side_w = max(3, bw // 6)
        for i in range(side_w):
            shade = self._darken(shadow_color, 1.0 - i / side_w * 0.5)
            cv2.line(img, (x2 - side_w + i, y1 + bevel),
                     (x2 - side_w + i, y2), shade, 1)

        # 4. 顶面高光
        for i in range(bevel):
            shade = self._lighten(top_color, 1.0 - i / bevel * 0.7)
            cv2.line(img, (x1 + 2, y1 + i), (x2 - side_w, y1 + i), shade, 1)

        # 5. 左边微高光
        cv2.line(img, (x1 + 1, y1 + bevel), (x1 + 1, y2),
                 self._lighten(front_color, 0.25), 1)

        # 6. 底部发光条（悬停/按下）
        if self.pressed or self.flash_counter > 0 or self.hovered:
            glow_color = (120, 200, 255) if (self.pressed or self.flash_counter > 0) else (150, 190, 230)
            cv2.line(img, (x1 + 3, y2 - 2), (x2 - side_w - 3, y2 - 2), glow_color, 2)

    # -------------------------------------------------------
    #  颜色工具
    # -------------------------------------------------------
    @staticmethod
    def _blend(c1, c2, t):
        """线性混合两个 BGR 颜色"""
        return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))

    @staticmethod
    def _darken(c, factor):
        """变暗（factor 0~1，越小越暗）"""
        return tuple(max(0, int(ci * factor)) for ci in c)

    @staticmethod
    def _lighten(c, factor):
        """变亮（向 255 混合）"""
        return tuple(min(255, int(ci + (255 - ci) * factor)) for ci in c)


# ============================================================
#  钢琴类
# ============================================================
class Piano:
    """虚拟钢琴主控制器"""

    def __init__(self, screen_w=1280, screen_h=720):
        self.screen_w = screen_w
        self.screen_h = screen_h

        # 钢琴在画面上方（琴在上，手在下）
        self.piano_top = 55               # 白键上边界（顶部状态栏下方）
        self.piano_bottom = 420           # 白键下边界（加长）
        self.black_bottom = 250           # 黑键下边界（再长点）

        self.keys = []            # 所有琴键
        self.pressed_notes = set()  # 当前按下的音符集合
        self.hovered_note = None   # 当前悬停的音符
        self.sound_engine = SoundEngine()
        self.last_played = ""     # 最近弹奏的音符（显示用）

        self._create_keys()

    # -------------------------------------------------------
    #  琴键初始化
    # -------------------------------------------------------
    def _create_keys(self):
        n_white = len(WHITE_NOTE_ORDER)
        white_w = self.screen_w / n_white
        center_x = self.screen_w / 2
        perspective = 0.0   # 白键平铺无透视
        key_width_ratio = 0.85  # 键宽占比，余下为缝隙

        # --- 先建白键 ---
        white_keys = []
        for i, note in enumerate(WHITE_NOTE_ORDER):
            slot_x1 = int(i * white_w)
            slot_x2 = int((i + 1) * white_w)
            pad = int(white_w * (1 - key_width_ratio) / 2)
            bot_x1 = slot_x1 + pad
            bot_x2 = slot_x2 - pad
            top_x1 = bot_x1
            top_x2 = bot_x2
            key = PianoKey(note, bot_x1, bot_x2,
                          self.piano_top, self.piano_bottom,
                          'white', top_x1, top_x2)
            self.keys.append(key)
            white_keys.append(key)

        # --- 黑键：两八度 ---
        black_map = {
            'C#4': (0,1), 'D#4': (1,2), 'F#4': (3,4), 'G#4': (4,5), 'A#4': (5,6),
            'C#5': (7,8), 'D#5': (8,9), 'F#5': (10,11), 'G#5': (11,12), 'A#5': (12,13),
        }
        black_ratio = 0.60  # 黑键占白键槽宽比例（加宽）
        for note, (left_idx, right_idx) in black_map.items():
            left_w, right_w = white_keys[left_idx], white_keys[right_idx]
            c_bot = left_w.x2
            c_top = c_bot  # 无透视，上下一致
            half_bot = int(white_w * black_ratio / 2)
            half_top = half_bot  # 无透视
            bot_x1 = c_bot - half_bot
            bot_x2 = c_bot + half_bot
            top_x1 = c_top - half_top
            top_x2 = c_top + half_top
            self.keys.append(PianoKey(note, bot_x1, bot_x2,
                                      self.piano_top, self.black_bottom,
                                      'black', top_x1, top_x2))

    # -------------------------------------------------------
    #  交互逻辑
    # -------------------------------------------------------
    def check_fingertip(self, x, y):
        """
        检查坐标 (x,y) 是否落在某个琴键上
        返回音符名，若不在任何琴键上则返回 None
        黑键优先级高于白键
        """
        for key in self.keys:
            if key.color_type == 'black' and key.contains(x, y):
                return key.name
        for key in self.keys:
            if key.color_type == 'white' and key.contains(x, y):
                return key.name
        return None

    def update_hover(self, fingertip_positions):
        """
        根据所有指尖坐标更新悬停状态
        fingertip_positions: [(x1,y1), (x2,y2), ...]
        """
        # 清除所有悬停
        for key in self.keys:
            key.set_hover(False)

        self.hovered_note = None
        for (x, y) in fingertip_positions:
            note = self.check_fingertip(x, y)
            if note and note not in self.pressed_notes:
                self.hovered_note = note
                for key in self.keys:
                    if key.name == note:
                        key.set_hover(True)
                        break
                break  # 只显示一个悬停预览（最近的指尖）

    def trigger_note(self, note_name):
        """触发一个音符：播放声音 + 琴键动画"""
        if note_name is None:
            return
        if note_name not in self.pressed_notes:
            self.pressed_notes.add(note_name)
            self.sound_engine.play(note_name)
            self.last_played = note_name
            # 找到对应琴键并按下
            for key in self.keys:
                if key.name == note_name:
                    key.press()

    def release_note(self, note_name):
        """释放一个音符"""
        if note_name in self.pressed_notes:
            self.pressed_notes.discard(note_name)
            for key in self.keys:
                if key.name == note_name:
                    key.release()

    def update_releases(self, active_notes):
        """
        根据当前活跃的音符集合，释放那些不再被按住的音符
        active_notes: set of note names currently being pressed
        """
        to_release = self.pressed_notes - active_notes
        for note in to_release:
            self.release_note(note)

    def update_animations(self):
        """更新所有琴键的动画状态"""
        for key in self.keys:
            key.update_animation()

    # -------------------------------------------------------
    #  绘制
    # -------------------------------------------------------
    def draw(self, img):
        """绘制完整钢琴：框架 → 白键 → 黑键"""
        self._draw_keyboard_frame(img)

        # 先画所有白键
        for key in self.keys:
            if key.color_type == 'white':
                key.draw(img)
        # 再画所有黑键
        for key in self.keys:
            if key.color_type == 'black':
                key.draw(img)

        # 琴键区上方分隔装饰线
        # 分隔线
        cv2.line(img, (0, self.piano_bottom + 1),
                 (self.screen_w, self.piano_bottom + 1), (100, 80, 55), 2)

    def _draw_keyboard_frame(self, img):
        """极光冰魄框架（暗蓝半透明）"""
        frame_top = self.piano_top - 14
        bot = self.piano_bottom + 6
        frame_canvas = np.zeros_like(img)
        cv2.rectangle(frame_canvas, (0, frame_top), (self.screen_w, bot),
                      (22, 16, 30), cv2.FILLED)
        cheek_w = 18
        cv2.rectangle(frame_canvas, (0, frame_top), (cheek_w, bot),
                      (30, 20, 38), cv2.FILLED)
        cv2.rectangle(frame_canvas, (self.screen_w - cheek_w, frame_top),
                      (self.screen_w, bot),
                      (30, 20, 38), cv2.FILLED)
        slip_top = self.piano_bottom - 8
        cv2.rectangle(frame_canvas, (cheek_w, slip_top),
                      (self.screen_w - cheek_w, bot),
                      (25, 15, 32), cv2.FILLED)
        cv2.rectangle(frame_canvas, (cheek_w, self.piano_top - 6),
                      (self.screen_w - cheek_w, self.piano_top),
                      (100, 60, 40), cv2.FILLED)
        cv2.rectangle(frame_canvas, (cheek_w, frame_top),
                      (self.screen_w - cheek_w, frame_top + 3),
                      (140, 120, 80), cv2.FILLED)
        mask = frame_canvas.astype(bool)
        img[mask] = cv2.addWeighted(frame_canvas, 0.55, img, 0.45, 0)[mask]

    def draw_guide_lines(self, img, fingertip_positions):
        """指尖向上连到琴键（手在下，琴在上）"""
        for (fx, fy) in fingertip_positions:
            note = self.check_fingertip(fx, fy)
            target_y = self.piano_bottom + 8
            if note is None:
                color = (80, 80, 90)
                self._draw_dashed_line(img, (fx, fy), (fx, target_y),
                                       color, dash_len=8, gap_len=6)
            else:
                color = (200, 180, 80)
                self._draw_dashed_line(img, (fx, fy), (fx, target_y),
                                       color, dash_len=6, gap_len=4)
                cv2.circle(img, (fx, fy - 5), 5, (220, 220, 100), cv2.FILLED)
                cv2.circle(img, (fx, fy - 5), 5, (255, 255, 200), 1)

    @staticmethod
    def _draw_dashed_line(img, pt1, pt2, color, dash_len=6, gap_len=4):
        """绘制虚线"""
        x1, y1 = pt1
        x2, y2 = pt2
        dist = int(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
        if dist == 0:
            return
        dx = (x2 - x1) / dist
        dy = (y2 - y1) / dist
        segment = dash_len + gap_len
        for i in range(0, dist, segment):
            sx = int(x1 + dx * i)
            sy = int(y1 + dy * i)
            ex = int(x1 + dx * min(i + dash_len, dist))
            ey = int(y1 + dy * min(i + dash_len, dist))
            cv2.line(img, (sx, sy), (ex, ey), color, 1, cv2.LINE_AA)

    def draw_ui(self, img):
        """顶部状态栏"""
        cv2.rectangle(img, (0, 0), (self.screen_w, 40), (20, 10, 15), cv2.FILLED)
        cv2.putText(img, "Virtual Piano  |  Q=quit  H=help",
                    (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 190, 175), 1)

        # 音符大字显示（琴键下方中央）
        if self.last_played:
            note_display = self.last_played.replace('#', '♯')
            cv2.putText(img, note_display,
                        (self.screen_w // 2 - 50, self.piano_bottom + 55),
                        cv2.FONT_HERSHEY_DUPLEX, 2.5, (140, 245, 160), 4, cv2.LINE_AA)

    def draw_help(self, img):
        """操作提示面板（左下角）"""
        help_lines = [
            "HOW TO PLAY",
            "",
            "Straight fingers = HOVER (no sound)",
            "Bend/Curl fingers = PRESS (plays!)",
            "All 10 fingers supported.",
            "",
            "Press H to hide.  Q to quit.",
        ]
        px, py = 10, self.screen_h - 220
        pw, ph = 400, 210
        panel = img.copy()
        cv2.rectangle(panel, (px, py), (px + pw, py + ph), (30, 30, 40), cv2.FILLED)
        cv2.addWeighted(panel, 0.75, img, 0.25, 0, img)
        cv2.rectangle(img, (px, py), (px + pw, py + ph), (80, 80, 100), 1)

        y = py + 30
        for line in help_lines:
            if line == "":
                y += 8
                continue
            is_title = line == "HOW TO PLAY"
            font_scale = 0.65 if is_title else 0.48
            color = (200, 220, 255) if is_title else (180, 180, 190)
            cv2.putText(img, line, (px + 15, y),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color,
                        2 if is_title else 1, cv2.LINE_AA)
            y += 22
