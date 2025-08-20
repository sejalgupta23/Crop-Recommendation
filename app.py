from flask import Flask, request, render_template
import numpy as np
import pandas
import sklearn
import pickle

#importing model
model = pickle.load(open('model2.pkl', 'rb'))

#creating flask app
app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    N = int(request.form['Nitrogen'])
    P = int(request.form['Phosporus'])
    K = int(request.form['Potassium'])
    temperature = float(request.form['Temperature'])
    humidity = float(request.form['Humidity'])
    ph = float(request.form['Ph'])
    rainfall = float(request.form['Rainfall'])

    features_list = [N, P, K, temperature, humidity, ph, rainfall]
    single_pred = np.array(features_list).reshape(1,-1)

    prediction = model.predict(single_pred)

    crops_list = {
        1: 'rice',
        2: 'maize',
        3: 'chickpea',
        4: 'kidneybeans',
        5: 'pigeonpeas',
        6: 'mothbeans',
        7: 'mungbean',
        8: 'blackgram',
        9: 'lentil',
        10: 'pomegranate',
        11: 'banana',
        12: 'mango',
        13: 'grapes',
        14: 'watermelon',
        15: 'muskmelon',
        16: 'apple',
        17: 'orange',
        18: 'papaya',
        19: 'coconut',
        20: 'cotton',
        21: 'jute',
        22: 'coffee'
    }

    if prediction[0] in crops_list:
        crop = crops_list[prediction[0]]
        result = "{} is the best crop to be cultivated".format(crop)

    else:
        result = print("Sorry, No suggestion according to this environment")

    return render_template('index.html', result = result)


#python main
if __name__ == "__main__":
    app.run(debug=True)
