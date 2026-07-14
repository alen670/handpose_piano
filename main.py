"""
手势虚拟钢琴 —— 主程序
双手指尖弹奏，摄像头实时捕捉手部动作，映射到屏幕上的钢琴键
"""

import os
import sys

# 确保工作目录在项目根目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

# 屏蔽 SDL/libpng 等 C 库的无害警告（重定向文件描述符 2）
_stderr_fd = os.dup(2)
_devnull_fd = os.open(os.devnull, os.O_WRONLY)
os.dup2(_devnull_fd, 2)
os.close(_devnull_fd)

import cv2
import numpy as np
import handpose as htm
from piano import Piano, NOTE_FREQS, WHITE_NOTE_ORDER, BLACK_KEY_POSITIONS


# ============================================================
#  指尖涟漪特效
# ============================================================
class Ripple:
    """按下琴键时的扩散波纹"""
    def __init__(self, x, y):
        self.x, self.y = x, y
        self.radius = 8.0
        self.max_radius = 50.0
        self.speed = 2.5
        self.alive = True

    def update(self):
        self.radius += self.speed
        if self.radius >= self.max_radius:
            self.alive = False

    def draw(self, img):
        if not self.alive:
            return
        alpha = 1.0 - (self.radius / self.max_radius)
        thickness = max(1, int(3 * alpha))
        color = (
            int(100 + 155 * alpha),
            int(180 + 75 * alpha),
            int(255 * alpha)
        )
        cv2.circle(img, (self.x, self.y), int(self.radius), color, thickness)


# ============================================================
#  弯曲检测（指节距离比，不受摄像头角度影响）
# ============================================================
# (指尖ID, PIP关节ID, MCP关节ID, 描述)
FINGER_DEFS = [
    (4,  3,  2,  "thumb"),
    (8,  6,  5,  "index"),
    (12, 10, 9,  "middle"),
    (16, 14, 13, "ring"),
    (20, 18, 17, "pinky"),
]
BEND_RATIO = 0.88       # 四指弯曲门槛：非常灵敏
THUMB_BEND_RATIO = 0.65 # 拇指弯曲门槛
CURLED_RATIO = 0.20     # 只有握拳才忽略


def is_finger_bending(tip, pip_joint, mcp_joint):
    """
    用指节距离比判断弯曲（不受摄像头角度影响）：
    ratio = dist(tip→pip) / dist(pip→mcp)
    手指伸直时 ratio ≈ 1.0，弯曲时 ratio 变小
    拇指解剖结构不同，使用独立的严格门槛
    """
    tip_id, tx, ty = tip
    _, px, py = pip_joint
    _, mx, my = mcp_joint

    d_tip_pip = ((tx - px) ** 2 + (ty - py) ** 2) ** 0.5
    d_pip_mcp = ((px - mx) ** 2 + (py - my) ** 2) ** 0.5

    if d_pip_mcp < 5:
        return False
    ratio = d_tip_pip / d_pip_mcp

    # 拇指用更严格的门槛（0.55），因为其伸直态 ratio 天然只有 0.5~0.7
    threshold = THUMB_BEND_RATIO if tip_id == 4 else BEND_RATIO
    return CURLED_RATIO < ratio <= threshold


def is_finger_fully_curled(tip, pip_joint, mcp_joint):
    """判断手指是否完全蜷缩"""
    tip_id, tx, ty = tip
    _, px, py = pip_joint
    _, mx, my = mcp_joint

    d_tip_pip = ((tx - px) ** 2 + (ty - py) ** 2) ** 0.5
    d_pip_mcp = ((px - mx) ** 2 + (py - my) ** 2) ** 0.5

    if d_pip_mcp < 5:
        return False
    return d_tip_pip / d_pip_mcp <= CURLED_RATIO


# ============================================================
#  主循环
# ============================================================
def main():
    # ---- 窗口设置 ----
    SCREEN_W, SCREEN_H = 1280, 720
    cv2.namedWindow("Virtual Piano", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Virtual Piano", SCREEN_W, SCREEN_H)

    # ---- 摄像头 ----
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] 无法打开摄像头！")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, SCREEN_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SCREEN_H)

    # ---- 手势检测器 ----
    detector = htm.handDetector(maxHands=2, detectionCon=0.75, trackCon=0.7)

    # ---- 钢琴 ----
    piano = Piano(SCREEN_W, SCREEN_H)

    # ---- 特效 & 状态 ----
    ripples = []
    show_help = True
    prev_active = set()

    print("=" * 50)
    print("  手势虚拟钢琴已启动！")
    print("  伸直手指 = 悬停预览（不发声）")
    print("  弯曲手指 = 按下弹奏（发声！）")
    print("  十指全支持  按 H 帮助  按 Q 退出")
    print("=" * 50)

    # ---- 主循环 ----
    while True:
        # ---------- 1. 读取摄像头帧 ----------
        success, img = cap.read()
        if not success:
            continue
        img = cv2.flip(img, 1)  # 镜像翻转，更自然

        # ---------- 2. 手部检测 ----------
        img = detector.findHands(img, draw=True)
        all_hands = detector.findAllPositions(img, draw=False)

        # ---------- 3. 指尖触发琴键 ----------
        active_notes = set()
        all_fingertips = []  # 收集所有指尖坐标用于引导线

        for hand_idx, hand_lms in enumerate(all_hands):
            if len(hand_lms) == 0:
                continue

            # 遍历全部 5 根手指
            for tip_id, pip_id, mcp_id, finger_name in FINGER_DEFS:
                tip = hand_lms[tip_id]       # [id, x, y]
                pip = hand_lms[pip_id]       # [id, x, y]
                mcp = hand_lms[mcp_id]       # [id, x, y]
                x, y = tip[1], tip[2]
                all_fingertips.append((x, y))

                # 检测手指状态（指节距离比法）
                bending = is_finger_bending(tip, pip, mcp)
                curled = is_finger_fully_curled(tip, pip, mcp)
                note = piano.check_fingertip(x, y)

                # --- 指尖球颜色（BGR格式）---
                if note is not None and bending:
                    dot_color = (50, 220, 50)      # 按下弹奏：绿色 (BGR)
                    dot_size = 16
                elif note is not None and not bending and not curled:
                    dot_color = (0, 230, 255)      # 悬停对准：黄色 (BGR)
                    dot_size = 12
                elif curled:
                    dot_color = (70, 70, 80)      # 完全蜷缩：深灰（忽略）
                    dot_size = 8
                else:
                    dot_color = (120, 120, 140)   # 空闲伸直：灰色
                    dot_size = 9

                # 绘制指尖球
                overlay = img.copy()
                cv2.circle(overlay, (x, y), dot_size, dot_color, cv2.FILLED)
                cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)
                cv2.circle(img, (x, y), dot_size, (255, 255, 255), 1)

                # 按压状态画外圈（完全蜷缩的不画）
                if bending:
                    cv2.circle(img, (x, y), dot_size + 4, dot_color, 2)
                elif curled:
                    pass  # 完全蜷缩：无额外标记，低调忽略

                # 指尖上方显示音符名（仅对准琴键时）
                if note is not None and not curled:
                    display = note.replace('#', '♯')
                    label_color = (50, 220, 50) if bending else (0, 230, 255)  # 绿/黄
                    cv2.putText(img, display,
                                (x - 18, y - 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, label_color, 2,
                                cv2.LINE_AA)

                # 只有弯曲 + 在琴键上才触发声音
                if note is not None and bending:
                    active_notes.add(note)
                    piano.trigger_note(note)
                    ripples.append(Ripple(x, y))

        # ---------- 3.5 悬停预览 + 引导线 ----------
        piano.update_hover(all_fingertips)

        # ---------- 4. 释放不再按下的音符 ----------
        piano.update_releases(active_notes)
        piano.update_animations()

        # ---------- 5. 绘制画面 ----------
        # 半透明暗化（琴键下方，手部区域）
        darken = img.copy()
        cv2.rectangle(darken, (0, piano.piano_bottom + 6), (SCREEN_W, SCREEN_H), (18, 12, 30), cv2.FILLED)
        cv2.addWeighted(darken, 0.25, img, 0.75, 0, img)

        # 绘制钢琴
        piano.draw(img)

        # 绘制引导线（在钢琴上方）
        piano.draw_guide_lines(img, all_fingertips)

        # 绘制波纹特效
        for r in ripples[:]:
            r.update()
            r.draw(img)
            if not r.alive:
                ripples.remove(r)

        # 绘制 UI
        piano.draw_ui(img)
        if show_help:
            piano.draw_help(img)

        # 双手指示
        if len(all_hands) >= 2:
            cv2.putText(img, "BOTH HANDS DETECTED",
                        (SCREEN_W - 320, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 1)

        # ---------- 6. 显示 ----------
        cv2.imshow("Virtual Piano", img)

        # ---------- 7. 键盘控制 ----------
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # Q 或 Esc
            break
        elif key == ord('h'):
            show_help = not show_help

    # ---- 清理 ----
    cap.release()
    cv2.destroyAllWindows()
    print("钢琴已关闭，再见！")


if __name__ == "__main__":
    main()
