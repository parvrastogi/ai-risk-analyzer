label_names = le.inverse_transform([predicted_class[0], y_test[0]])

print("Predicted:", label_names[0])
print("Actual:", label_names[1])


