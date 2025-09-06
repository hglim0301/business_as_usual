from keras.callbacks import CSVLogger, ModelCheckpoint, EarlyStopping
from keras.callbacks import ReduceLROnPlateau
from keras.preprocessing.image import ImageDataGenerator
from utils.dataset import DataManager
from utils.dataset import split_data
from utils.preprocessor import preprocess_input
from utils.cnn import mini_XCEPTION

batch_size = 32
num_epochs = 10000
input_shape = (64, 64, 1)
validation_split = .2
verbose = 1
num_classes = 7
patience = 50
log_file_path = "C:\\Users\\jongw\\OneDrive\\바탕 화면\\인하대학교\\3학년 1학기\\데이터마이닝\\데이터마이닝_조별과제\\코드\\models\\emotion_training.log"

data_generator = ImageDataGenerator(
    featurewise_center=False,
    featurewise_std_normalization=False,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=.1,
    horizontal_flip=True
)

model = mini_XCEPTION(input_shape, num_classes)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

early_stop = EarlyStopping('val_loss', patience=patience)
csv_logger = CSVLogger(log_file_path, append=False)
model_checkpoint = ModelCheckpoint('emotion_model.hdf5', 'val_loss', verbose=1, save_best_only=True)
reduce_lr = ReduceLROnPlateau('val_loss', factor=0.1, patience=int(patience/4), verbose=1)
callbacks = [model_checkpoint, csv_logger, early_stop, reduce_lr]

data_loader = DataManager('fer2013', image_size=input_shape[:2])
faces, emotions = data_loader.get_data()
faces = preprocess_input(faces)
num_samples, num_classes = emotions.shape

train_data, val_data = split_data(faces, emotions, validation_split)
train_faces, train_emotions = train_data

model.fit_generator(
    data_generator.flow(train_faces, train_emotions, batch_size),
    steps_per_epoch = len(train_faces) / batch_size,
    epochs = num_epochs, 
    verbose=1, 
    callbacks=callbacks,
    validation_data = val_data
)