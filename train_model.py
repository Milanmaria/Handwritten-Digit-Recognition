from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_digits
digits= load_digits()
x= digits.data
y=digits.target
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
model = KNeighborsClassifier(n_neighbors=3)
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test,y_pred)
print(f"Model Accuracy:{accuracy*100:2f}%")
print("predicted digits:",y_pred[:10])
print("Actual digits:",y_test[:10])
print("Training images:",len(x_train))
print("Testing images:",len(x_test))
print("Model Training Completed!")