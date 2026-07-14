"""
手势检测模块 —— 基于 MediaPipe Hands
在手势画图项目基础上扩展，增加了多手检测支持
"""
import cv2
import mediapipe as mp


class handDetector():
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon)
        self.mpDraw = mp.solutions.drawing_utils
        # 指尖 landmark ID：拇指、食指、中指、无名指、小指
        self.tipIds = [4, 8, 12, 16, 20]

    def findHands(self, img, draw=True):
        """检测手部并可选画出骨架连线"""
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms,
                                               self.mpHands.HAND_CONNECTIONS)
        return img

    def findPosition(self, img, handNo=0, draw=True):
        """获取指定手的全部 21 个关键点坐标 [id, x, y]"""
        self.lmList = []

        if self.results.multi_hand_landmarks:
            if handNo < len(self.results.multi_hand_landmarks):
                myHand = self.results.multi_hand_landmarks[handNo]
                h, w, c = img.shape
                for id, lm in enumerate(myHand.landmark):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    self.lmList.append([id, cx, cy])
                    if draw:
                        cv2.circle(img, (cx, cy), 8, (255, 0, 255), cv2.FILLED)

        return self.lmList

    def findAllPositions(self, img, draw=False):
        """【新增】获取所有手的全部关键点，返回列表：[[hand0的21个点], [hand1的21个点], ...]"""
        allHands = []

        if self.results.multi_hand_landmarks:
            h, w, c = img.shape
            for handLms in self.results.multi_hand_landmarks:
                lmList = []
                for id, lm in enumerate(handLms.landmark):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lmList.append([id, cx, cy])
                    if draw:
                        cv2.circle(img, (cx, cy), 6, (0, 255, 255), cv2.FILLED)
                allHands.append(lmList)

        return allHands

    def fingersUp(self):
        """判断 5 根手指是否竖起 [拇指, 食指, 中指, 无名指, 小指]，1=竖起, 0=弯下"""
        fingers = []

        if len(self.lmList) == 0:
            return [0, 0, 0, 0, 0]

        # 拇指：比较 tip(4) 和 ip(3) 的 x 坐标
        if self.lmList[self.tipIds[0]][1] < self.lmList[self.tipIds[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)

        # 其余四指：比较 tip 和 pip（往下两节）的 y 坐标
        for id in range(1, 5):
            if self.lmList[self.tipIds[id]][2] < self.lmList[self.tipIds[id] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers


def main():
    """测试：运行查看手部关键点坐标"""
    cap = cv2.VideoCapture(0)
    cap.set(3, 1280)
    cap.set(4, 720)
    detector = handDetector(maxHands=2, detectionCon=0.75)

    while True:
        success, img = cap.read()
        img = cv2.flip(img, 1)
        img = detector.findHands(img)

        all_hands = detector.findAllPositions(img, draw=True)
        if all_hands:
            for i, hand in enumerate(all_hands):
                # 打印食指指尖坐标
                print(f"Hand {i}: index tip = ({hand[8][1]}, {hand[8][2]})")

        cv2.imshow("Hand Pose Test", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
