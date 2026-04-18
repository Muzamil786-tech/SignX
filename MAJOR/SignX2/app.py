from flask import Flask, render_template, Response
import cv2
import mediapipe as mp
import pickle
import pyttsx3

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model/sign_model.pkl", "rb"))

# Camera
cap = cv2.VideoCapture(0)

# Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

sentence = ""
last_spoken = ""


def generate_frames():
    global sentence

    while True:

        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:

            for hand_landmarks in result.multi_hand_landmarks:

                data = []

                for lm in hand_landmarks.landmark:
                    data.append(lm.x)
                    data.append(lm.y)

                prediction = model.predict([data])[0]
                sentence = prediction

                # 🔵 BLUE TEXT (with glow effect)
                # Glow layer
                cv2.putText(frame, prediction, (30, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            2.2, (255, 100, 50), 6)

                # Main text
                cv2.putText(frame, prediction, (30, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            2, (255, 200, 100), 3)

                # 🔵 BLUE HAND LANDMARKS
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=3),
                    mp_draw.DrawingSpec(color=(255, 150, 50), thickness=2)
                )

        # Convert frame to bytes
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template("index.html")


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/text')
def text():
    return sentence


@app.route('/speak')
def speak():
    global sentence, last_spoken

    if sentence != "" and sentence != last_spoken:

        engine = pyttsx3.init()

        engine.say(sentence)
        engine.runAndWait()

        last_spoken = sentence

    return "OK"


if __name__ == "__main__":
    app.run(debug=True)