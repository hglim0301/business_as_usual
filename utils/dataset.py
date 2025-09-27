import cv2
import numpy as np
import pandas as pd

class DataManager:
    def __init__(self, dataset_path="C:\\Users\\jongw\\OneDrive\\바탕 화면\\인하대학교\\3학년 1학기\\데이터마이닝\\데이터마이닝_조별과제\\fer2013.csv", image_size=(48, 48)):
        self.dataset_path = dataset_path
        self.image_size = image_size

    def get_data(self):
        return self.load_fer2013()

    def load_fer2013(self):
        data = pd.read_csv(self.dataset_path)
        pixels = data['pixels'].tolist()
        w, h = 48, 48

        faces = []
        for row in pixels:
            pixel_values = [int(p) for p in row.split(' ')]
            face_array = np.asarray(pixel_values, dtype='uint8').reshape(w, h)
            resized_face = cv2.resize(face_array, self.image_size)
            faces.append(resized_face)

        faces = np.expand_dims(np.array(faces, dtype='float32'), -1)
        emotions = pd.get_dummies(data['emotion']).values

        return faces, emotions

def split_data(x, y, validation_split=0.2):
    n = len(x)
    split = int(n * (1 - validation_split))

    return (x[:split], y[:split]), (x[split:], y[split:])