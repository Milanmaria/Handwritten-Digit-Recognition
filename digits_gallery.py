from sklearn.datasets import load_digits
import matplotlib.pyplot as plt
digits = load_digits()
fig,axes = plt.subplots(2,5,figsize=(10,5))
for number,ax in enumerate(axes.flat):
    index = next(i for i,label in enumerate(digits.target)if label==number)
    ax.imshow(digits.images[index],cmap="gray_r",interpolation="nearest")
    ax.set_title(f"Label:{number}")
plt.tight_layout()
plt.show()   
