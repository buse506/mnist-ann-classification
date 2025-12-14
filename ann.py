"""
Mnist veri seti:
     rakamlama: 0-9 toplamda 10 sınıf var
     28x28 piksel boyutunda resim var
     grayscale (siyah beyaz resim)
     60000 eğitim 10000 veri seti
     
     IMAGE PROCESSİNG:
     histogram eşitleme: kontrast iyileştirme
     gaussian blur: gürültü azaltma
     canny edge detection:kenar tespiti


     ANN(artifical neural network) ile Mnist veri setini sınıflandırma


"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam




(x_train, y_train),(x_test, y_test) = mnist.load_data()
print(f"x_train_shape: {x_train.shape}")
print(f"y_train_shape: {y_train.shape}")

"""
x_train_shape: (60000, 28, 28)
y_train_shape: (60000,)

"""
#image preprocessing

img = x_train[0]

stages = {"original":img}

# histogram eşitleme

eq = cv2.equalizeHist(img)
stages["histogram eşitleme"]= eq


#gaussian blur: gürültü azaltma

blur = cv2.GaussianBlur(eq, [5,5], 0)
stages["gaussian blur"] = blur

#canny ile kenar tespiti

edges = cv2.Canny(blur, 50, 150)
stages["canny kenarları"] = edges


fig, axes = plt.subplots(2, 2, figsize=(6, 6))
axes = axes.flat
for ax, (title, im) in zip(axes, stages.items()):
     
     ax.imshow(im, cmap="gray")
     ax.set_title(title)
     ax.axis("off")


plt.suptitle("mnist image processing")
plt.tight_layout()
plt.show()



#preprocessing fonksiyonu

def preprocess_image(img):
     img_eq= cv2.equalizeHist(img)
     img_blur =cv2.GaussianBlur(img_eq, (5,5), 0)
     img_edges=cv2.Canny(img_blur, 50, 150)
     features = img_edges.astype(np.float32).flatten()/255.0
     return features


num_train = 10000
num_test=2000

# EĞİTİM VERİSİ
x_train_processed = [preprocess_image(img) for img in x_train[:num_train]]
x_train = np.array(x_train_processed)
y_train_sub = y_train[:num_train]

# TEST VERİSİ
x_test_processed = [preprocess_image(img) for img in x_test[:num_test]]
x_test = np.array(x_test_processed)
y_test_sub = y_test[:num_test]



#ann model creation

model = Sequential([
     Dense(128, activation = "relu", input_shape =(784,)),
     Dropout(0.5),
     Dense(64, activation="relu"),
     Dense(10, activation="softmax")])


#compile model

model.compile(
     optimizer = Adam(learning_rate=0.001),
     loss = "sparse_categorical_crossentropy",
     metrics= ["accuracy"]
)


print(model.summary())


history = model.fit(
     x_train, y_train_sub,
     validation_data = (x_test,y_test_sub),
     epochs=50,
     batch_size = 32,
     verbose=2
)



test_loss, test_acc = model.evaluate(x_test,y_test_sub)
print(f"test loss: {test_loss:.4f}, test accuracy:{test_acc:.4f}")

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history["loss"], label = "validation loss")
plt.plot(history.history["val_loss"], label="validation loss")
plt.title("loss")
plt.xlabel("Epochs")
plt.ylabel("loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history["accuracy"], label="training accuracy")
plt.plot(history.history["val_accuracy"], label="validation accuracy")

plt.title("accuracy")
plt.xlabel("Epochs")
plt.ylabel("loss")
plt.legend()

plt.tight_layout()
plt.show()
