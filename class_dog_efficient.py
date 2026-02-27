import numpy as np
# import tensorflow as tfds
import tensorflow as tf  
import matplotlib.pyplot as plt
import keras
import os
import glob
from keras import layers 
from keras.applications import EfficientNetB0
from sklearn.model_selection import train_test_split
from keras.preprocessing import image

# print("GPUs:", tf.config.list_physical_devices('GPU'))

IMG_SIZE = 128
BATCH_SIZE = 64

dataset_name = "D:/main_project_vi/dog_breed_classification/Images"

cls_name = []
for cls in os.listdir(dataset_name):
    cls_name.append(cls.split('-')[1])

NUM_CLASSES = len(cls_name)

images_list = []
labels_list = []

for idx, cls in enumerate(os.listdir(dataset_name)):
    cls_folder = os.path.join(dataset_name, cls)
    for file_name in os.listdir(os.path.join(cls_folder)):
        img_path = cls_folder + '/' + file_name
        img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
        image_array = image.img_to_array(img)
        
        images_list.append(image_array)
        labels_list.append(idx)


images = np.array(images_list, dtype=np.float32)
labels = np.array(labels_list, dtype=np.int32)

x_train, x_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42, stratify=labels)
ds_train = tf.data.Dataset.from_tensor_slices((x_train, y_train))
ds_test = tf.data.Dataset.from_tensor_slices((x_test, y_test))


for i, (image, label) in enumerate(ds_train.take(9)):
    ax = plt.subplot(3, 3, i + 1)
    plt.imshow(image.numpy().astype("uint8"))
    plt.title("{}".format(cls_name[label]))
    plt.axis('off')




img_augmentation_layers = [
    layers.RandomRotation(factor=0.15),
    layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
    layers.RandomFlip(),
    layers.RandomContrast(factor=0.1),
]


def img_augmentation(images):
    for layer in img_augmentation_layers:
        images = layer(images)
    return images


for image, label in ds_train.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        aug_img = img_augmentation(np.expand_dims(image.numpy(), axis=0))
        aug_img = np.array(aug_img)
        plt.imshow(aug_img[0].astype("uint8"))
        plt.title("{}".format(cls_name[label]))
        plt.axis("off")



# One-hot / categorical encoding
def input_preprocess_train(image, label):
    image = img_augmentation(image)
    label = tf.one_hot(label, NUM_CLASSES)
    return image, label

def input_preprocess_test(image, label):
    label = tf.one_hot(label, NUM_CLASSES)
    return image, label


# One-hot / categorical encoding
def input_preprocess_train(image, label):
    image = img_augmentation(image)
    label = tf.one_hot(label, NUM_CLASSES)
    return image, label


def input_preprocess_test(image, label):
    label = tf.one_hot(label, NUM_CLASSES)
    return image, label


ds_train = ds_train.map(input_preprocess_train, num_parallel_calls=tf.data.AUTOTUNE)
ds_train = ds_train.batch(batch_size=BATCH_SIZE, drop_remainder=True)
ds_train = ds_train.prefetch(tf.data.AUTOTUNE)

ds_test = ds_test.map(input_preprocess_test, num_parallel_calls=tf.data.AUTOTUNE)
ds_test = ds_test.batch(batch_size=BATCH_SIZE, drop_remainder=True)


# train 
model = EfficientNetB0(
    include_top=True,
    weights=None,
    classes=NUM_CLASSES,
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
)
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

model.summary()

epochs = 40 
hist = model.fit(ds_train, epochs=epochs, validation_data=ds_test)




def plot_hist(hist):
    plt.plot(hist.history["accuracy"])
    plt.plot(hist.history["val_accuracy"])
    plt.title("model accuracy")
    plt.ylabel("accuracy")
    plt.xlabel("epoch")
    plt.legend(["train", "validation"], loc="upper left")
    plt.show()


plot_hist(hist)