import cv2
import mediapipe as mp
import csv

GESTURE_NAME = input("Enter gesture label: ")

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

drawer = mp.solutions.drawing_utils

with open("data/gestures.csv","a",newline="") as f:

    writer = csv.writer(f)

    while True:

        ret,frame = cap.read()
        frame = cv2.flip(frame,1)

        rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:

                landmarks=[]

                for lm in hand.landmark:
                    landmarks.extend([lm.x,lm.y])

                writer.writerow(landmarks+[GESTURE_NAME])

                drawer.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

        cv2.imshow("Collecting Data",frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
