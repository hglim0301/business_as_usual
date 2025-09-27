import numpy as np
from random import shuffle
import scipy.ndimage as ndi
import cv2
import imageio

def preprocess_input(x, v2=True):
    x = x.astype('float32')
    x = x / 255.0

    if v2:
        x = x - 0.5
        x = x * 2.0

    return x

def imread(image_name):
    return imageio.imread(image_name)

def imresize(image_array, size):
    return cv2.resize(image_array, size)

def to_categorical(integer_classes, num_classes=2):
    integer_classes = np.asarray(integer_classes, dtype='int')
    num_samples = integer_classes.shape[0]
    categorical = np.zeros((num_samples, num_classes))
    categorical[np.arange(num_samples), integer_classes] = 1
    
    return categorical

class ImageGenerator:
    def __init__(
        self, ground_truth_data, batch_size, image_size, train_keys, validation_keys,
        ground_truth_transformer=None, path_prefix=None, saturation_var=0.5, brightness_var=0.5, 
        contrast_var=0.5, lighting_std=0.5, horizontal_flip_probability=0.5, vertical_flip_probability=0.5, 
        do_random_crop=False, grayscale=False, zoom_range=[0.75, 1.25], translation_factor=0.3
    ):
        self.ground_truth_data = ground_truth_data
        self.ground_truth_transformer = ground_truth_transformer
        self.batch_size = batch_size
        self.path_prefix = path_prefix
        self.train_keys = train_keys
        self.validation_keys = validation_keys
        self.image_size = image_size
        self.grayscale = grayscale
        self.zoom_range = zoom_range
        self.translation_factor = translation_factor
        self.lighting_std = lighting_std
        self.horizontal_flip_probability = horizontal_flip_probability
        self.vertical_flip_probability = vertical_flip_probability
        self.do_random_crop = do_random_crop

        self.color_jitter = []
        if saturation_var:
            self.saturation_var = saturation_var
            self.color_jitter.append(self.saturation)
        if brightness_var:
            self.brightness_var = brightness_var
            self.color_jitter.append(self.brightness)
        if contrast_var:
            self.contrast_var = contrast_var
            self.color_jitter.append(self.contrast)

    def _do_random_crop(self, image):
        h, w = image.shape[:2]
        dx = np.random.uniform(0, self.translation_factor * w)
        dy = np.random.uniform(0, self.translation_factor * h)
        scale = np.random.uniform(*self.zoom_range)
        matrix = np.array([[scale, 0], [0, scale]])
        offset = np.array([dx, dy])
        channels = np.rollaxis(image, -1, 0)
        transformed = [
            ndi.affine_transform(c, matrix, offset=offset, order=0, mode='nearest')
            for c in channels
        ]
        return np.rollaxis(np.stack(transformed), 0, 3)

    def do_random_rotation(self, image):
        return self._do_random_crop(image)

    def _gray_scale(self, image):
        return image.dot([0.299, 0.587, 0.114])

    def saturation(self, image):
        gray = self._gray_scale(image)
        alpha = np.random.uniform(1 - self.saturation_var, 1 + self.saturation_var)
        return np.clip(alpha * image + (1 - alpha) * gray[..., None], 0, 255)

    def brightness(self, image):
        alpha = np.random.uniform(1 - self.brightness_var, 1 + self.brightness_var)
        return np.clip(alpha * image, 0, 255)

    def contrast(self, image):
        gray_mean = self._gray_scale(image).mean()
        alpha = np.random.uniform(1 - self.contrast_var, 1 + self.contrast_var)
        return np.clip(image * alpha + (1 - alpha) * gray_mean, 0, 255)

    def lighting(self, image):
        cov = np.cov(image.reshape(-1, 3) / 255.0, rowvar=False)
        vals, vecs = np.linalg.eigh(cov)
        noise = vecs @ (vals * np.random.randn(3)) * 255
        return np.clip(image + noise, 0, 255)

    def horizontal_flip(self, image, boxes=None):
        if np.random.rand() < self.horizontal_flip_probability:
            image = image[:, ::-1]
            if boxes is not None:
                boxes[:, [0, 2]] = 1 - boxes[:, [2, 0]]
        return image, boxes

    def vertical_flip(self, image, boxes=None):
        if np.random.rand() < self.vertical_flip_probability:
            image = image[::-1]
            if boxes is not None:
                boxes[:, [1, 3]] = 1 - boxes[:, [3, 1]]
        return image, boxes

    def transform(self, image, boxes=None):
        shuffle(self.color_jitter)
        for fn in self.color_jitter:
            image = fn(image)
        if self.lighting_std:
            image = self.lighting(image)
        image, boxes = self.horizontal_flip(image, boxes)
        image, boxes = self.vertical_flip(image, boxes)
        return image, boxes

    def preprocess_images(self, images):
        return preprocess_input(images)

    def flow(self, mode='train'):
        while True:
            if mode == 'train':
                shuffle(self.train_keys)
                keys = self.train_keys
            elif mode in ['val', 'demo']:
                shuffle(self.validation_keys)
                keys = self.validation_keys
            else:
                raise ValueError(f"Invalid mode: {mode}")

            inputs, targets = [], []

            for key in keys:
                img_path = self.path_prefix + key
                image = imread(img_path)
                image = imresize(image, self.image_size)
                if image.ndim != 3:
                    continue

                label = self.ground_truth_data[key]
                if self.do_random_crop:
                    image = self._do_random_crop(image)

                image = image.astype('float32')

                if mode in ['train', 'demo']:
                    if self.ground_truth_transformer:
                        image, label = self.transform(image, label)
                        label = self.ground_truth_transformer.assign_boxes(label)
                    else:
                        image = self.transform(image)[0]

                if self.grayscale:
                    image = cv2.cvtColor(image.astype('uint8'), cv2.COLOR_RGB2GRAY).astype('float32')
                    image = np.expand_dims(image, -1)

                inputs.append(image)
                targets.append(label)

                if len(targets) == self.batch_size:
                    inputs = np.asarray(inputs)
                    targets = np.asarray(targets)
                    targets = to_categorical(targets)

                    if mode in ['train', 'val']:
                        inputs = self.preprocess_images(inputs)
                        yield self._wrap_in_dictionary(inputs, targets)
                    elif mode == 'demo':
                        yield self._wrap_in_dictionary(inputs, targets)

                    inputs, targets = [], []

    def _wrap_in_dictionary(self, images, targets):
        return [{'input_1': images}, {'predictions': targets}]
