import tensorflow as tf
from tensorflow.keras import layers, Sequential
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def create_model(num_classes, use_pretrained=False):
    model = Sequential()
    
    if use_pretrained:
        base_model = MobileNetV2(input_shape=(180, 180, 3), include_top=False, weights='imagenet')
        model.add(base_model)
        model.add(layers.GlobalAveragePooling2D())
    else:
        model.add(layers.experimental.preprocessing.Rescaling(1./255, input_shape=(180, 180, 3)))  # Normalize input

    # Data augmentation
    datagen = ImageDataGenerator(
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    model.add(layers.Conv2D(32, kernel_size=(3,3), activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPool2D(pool_size=(2,2)))

    model.add(layers.Conv2D(64, kernel_size=(3,3), activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPool2D(pool_size=(2,2)))

    model.add(layers.Conv2D(128, kernel_size=(3,3), activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPool2D(pool_size=(2,2)))

    model.add(layers.Dropout(0.5))  # Prevent overfitting

    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dropout(0.25))
    model.add(layers.Dense(num_classes, activation='softmax'))  # Output layer

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()
    return model

# Example usage
if __name__ == "__main__":
    num_classes = 10  # Adjust according to your dataset
    model = create_model(num_classes, use_pretrained=True)