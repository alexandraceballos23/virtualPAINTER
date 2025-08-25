import cv2
import mediapipe as mp
import numpy as np 

cap = cv2.VideoCapture(3)
cap.set(3, 800)
cap.set(4, 600)

mpHands = mp.solutions.hands 
hands = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.7)
npDraw = mp.solutions.drawing_utils

colors = [
    (0, 0, 225),
    (255, 0, 0),
    (0, 255, 0),
    (226, 43, 138),
    (255, 255, 0),
    (0, 255, 255),
    (0, 0, 0),
]
labels = ["Red", "Blue", "Green", "Purple", "Cyan", "Yellow", "Erase"]

color = colors[0]
xp, yp = 0, 0
brush_thicknnes = 10
erase_thicknnes = 10
header_height = 100

canvas = None

while True:
    success,frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), np.uint8)

        section_width = w // len(colors)
        for i, (label,col) in enumerate(zip(labels, colors)):
            cv2.rectangle(frame, (i* section_width, 0), ((1 + 1) * section_width, header_height), col, -1) 
            text_color = (255, 255, 255) if col != (255, 255,) else (0, 0, 0)
            cv2.putText(frame, label, (1 * section_width + 20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5,text_color, 2)

    ImgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(ImgRGB)

    if results.multi_hand_landmarks: 
        for handLms in results.multi_hand_landmarks:
            landmarks = []
            for id, ln in enumerate(handLms.landmark):
                cx, cy = int(ln.x * w), int(ln.y * h)
                landmarks.append((id, cx, cy))
                npDraw.draw_landmarks(frame, handLms, mpHands.HAND_CONNECTION)

            x1, y1 = landmarks[8][1:]
            x2, y2 = landmarks[12][1:]

            if y1 < landmarks[8][2] and y2 < landmarks [12][1:]:
                xp, yp = 0, 0
                if y1 < header_height:
                    section_index = min(max(x1 // section_width, 0),len(colors) -1)
                    color = colors[section_index]

            elif y1 < landmarks[6][2] < landmarks[10][2]:
                if xp == 0 and yp == 0:
                    xp, yp = x1, y1 
                thickness = erase_thicknnes if color == (0, 0, 0) else brush_thicknnes
                cv2.line(canvas, (xp, yp), (x1, y1), color, thickness)
                xp, yp, = x1, y1 

    else:
        xp, yp = 0, 0

    imgGray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
    
    frame_with_canvas = cv2.bitwise_and(frame, cv2.cvtColor(imgInv, cv2.COLOR_BGR2GRAY))
    frame_with_canvas = cv2.bitwise_or(frame, canvas)

    cv2.imshow('Virtual Painter Lesxa', frame_with_canvas)
    cv2.imshow("Lesxa's canvas", canvas)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
cap.release()



