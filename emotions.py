import os
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
import cv2
import numpy as np
from keras.models import load_model
from keras.optimizers import Adam
from statistics import mode


def draw_bounding_box(face_coordinates, image_array, color):
    x, y, w, h = face_coordinates
    cv2.rectangle(image_array, (x, y), (x + w, y + h), color, 2)

def apply_offsets(face_coordinates, offsets):
    x, y, width, height = face_coordinates
    x_off, y_off = offsets

    return (x - x_off, x + width + x_off, y - y_off, y + height + y_off)

def draw_text(coordinates, image_array, text, color, x_offset=0, y_offset=0, font_scale=2, thickness=2):
    x, y = coordinates[:2]
    cv2.putText(
        image_array, 
        text, 
        (x + x_offset, y + y_offset),
        cv2.FONT_HERSHEY_SIMPLEX, 
        font_scale, 
        color, 
        thickness, 
        cv2.LINE_AA
    )

def get_labels():
    return {0:'angry', 1:'disgust', 2:'fear', 3:'happy', 4:'sad', 5:'surprise', 6:'neutral'}

def preprocess_input(x, v2=True):
    x = x.astype('float32')
    x = x / 255.0

    if v2:
        x = x - 0.5
        x = x * 2.0

    return x

USE_WEBCAM = True

#emotion_model_path = 'C:/Users/82104/Desktop/인하/3-2/토1300_SW융합프로젝트2-최성용/business_as_usual-main/business_as_usual-main/Emotion_Model/models/emotion_model.hdf5'
emotion_model_path = os.path.abspath('./emotion_model.hdf5')
emotion_labels = get_labels()

frame_window = 10
emotion_offsets = (20, 40)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
#emotion_classifier = load_model(emotion_model_path, custom_objects={'Adam':Adam})
emotion_classifier = load_model(emotion_model_path,compile=False)
emotion_target_size = emotion_classifier.input_shape[1:3]
emotion_window = []

cv2.namedWindow('window_frame')
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, bgr_image = cap.read()
    if not ret:
        break

    gray_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

    faces = face_cascade.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    for face_coordinates in faces:
        x1, x2, y1, y2 = apply_offsets(face_coordinates, emotion_offsets)
        gray_face = gray_image[y1:y2, x1:x2]

        try:
            gray_face = cv2.resize(gray_face, emotion_target_size)
        except:
            continue

        gray_face = preprocess_input(gray_face, True)
        gray_face = np.expand_dims(gray_face, 0)
        gray_face = np.expand_dims(gray_face, -1)

        emotion_prediction = emotion_classifier.predict(gray_face)
        emotion_probability = np.max(emotion_prediction)
        emotion_label_arg = np.argmax(emotion_prediction)
        emotion_text = emotion_labels[emotion_label_arg]
        emotion_window.append(emotion_text)

        if len(emotion_window) > frame_window:
            emotion_window.pop(0)

        try:
            emotion_mode = mode(emotion_window)
        except:
            continue
        
        if emotion_text == 'angry':
            color = emotion_probability * np.array((255, 0, 0))
        elif emotion_text == 'sad':
            color = emotion_probability * np.array((0, 0, 255))
        elif emotion_text == 'happy':
            color = emotion_probability * np.array((255, 255, 0))
        elif emotion_text == 'surprise':
            color = emotion_probability * np.array((0, 255, 255))
        else:
            color = emotion_probability * np.array((0, 255, 0))

        color = color.astype(int).tolist()
        draw_bounding_box(face_coordinates, rgb_image, color)
        draw_text(face_coordinates, rgb_image, emotion_mode, color, 0, -45, 1, 1)

    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    cv2.imshow('window_frame', bgr_image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()