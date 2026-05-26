from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load Model
model = pickle.load(open('models/best_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    Age = int(request.form['Age'])
    KM = int(request.form['KM'])
    HP = int(request.form['HP'])
    CC = int(request.form['CC'])
    Weight = int(request.form['Weight'])

    # Dummy values for remaining columns
    data = np.array([[1,1,Age,1,2004,KM,1,HP,1,1,0,CC,4,4,5,100,Weight,
                      1,1,12,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]])

    prediction = model.predict(data)

    return render_template('index.html',
                           prediction_text=f'Predicted Price: ₹ {round(prediction[0],2)}')

if __name__ == '__main__':
    app.run(debug=True)